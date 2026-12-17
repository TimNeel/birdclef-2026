"""Label parsing and the PyTorch datasets used to train bird_v17."""

import ast
import os

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from birdclef.audio import (
    DURATION,
    HOP_LENGTH,
    N_MELS,
    SR,
    TARGET_FRAMES,
    fix_frames,
    log_mel,
    standardize,
)
from birdclef.perch import PERCH_DIM


def time_to_seconds(t: str) -> int:
    """Whole seconds in an 'HH:MM:SS' timestamp from the soundscape labels."""
    h, m, s = str(t).split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def split_labels(value) -> list[str]:
    """Species codes in a ';'-separated soundscape label, such as '22961;23158'."""
    return [s.strip() for s in str(value).split(";") if s.strip()]


def secondary_labels(value) -> list[str]:
    """Species codes in train.csv's secondary_labels, a list literal such as "['22961']".

    Missing or malformed values give an empty list.
    """
    try:
        return [str(s).strip() for s in ast.literal_eval(str(value))]
    except (ValueError, SyntaxError):
        return []


def spec_augment(mel: np.ndarray) -> np.ndarray:
    """SpecAugment, in place: zero 1-2 bands of 5-19 mel bins and 1-2 spans of 10-39 frames."""
    for _ in range(np.random.randint(1, 3)):
        f = np.random.randint(5, 20)
        f0 = np.random.randint(0, max(1, mel.shape[0] - f))
        mel[f0 : f0 + f, :] = 0.0
    for _ in range(np.random.randint(1, 3)):
        t = np.random.randint(10, 40)
        t0 = np.random.randint(0, max(1, mel.shape[1] - t))
        mel[:, t0 : t0 + t] = 0.0
    return mel


def _to_image(mel: np.ndarray) -> torch.Tensor:
    """(n_mels, frames) array -> (3, n_mels, frames) tensor: the ImageNet backbone wants RGB."""
    return torch.tensor(mel, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)


class TrainMelDataset(Dataset):
    """Training windows from train_audio clips and labelled soundscape segments.

    Entry i is a cached log-mel (mel_files[i]), a cached waveform or None
    (raw_audio_files[i]), a cached Perch embedding or None (perch_emb_files[i]), and a label
    vector (labels[i]: 1 for the primary species, 0.5 for secondary ones).

    Each item is (mel, label, perch_emb, has_perch):

    - mel: (3, 128, 312) float tensor, a standardised log-mel of one 5 s window
    - label: (num_classes,) float tensor
    - perch_emb: (perch_dim,) float tensor, zeros if the entry has no Perch embedding
    - has_perch: bool tensor, whether perch_emb is real; it masks the distillation loss

    With augment=True, every item is mixed with a random partner (MixUp, weight >= 0.5 on
    the item itself) and then masked with SpecAugment. Two train_audio entries are mixed as
    waveforms, before the mel; a pair that includes a soundscape entry, which has no cached
    waveform, is mixed as mels. Labels and Perch embeddings use the same weight.
    """

    def __init__(
        self,
        mel_files: list[str],
        raw_audio_files: list[str | None],
        perch_emb_files: list[str | None],
        labels: list[np.ndarray],
        *,
        perch_dim: int = PERCH_DIM,
        target_frames: int = TARGET_FRAMES,
        augment: bool = True,
        mixup_alpha: float = 1.0,
        sr: int = SR,
        duration: float = DURATION,
    ):
        self.mel_files = mel_files
        self.raw_audio_files = raw_audio_files
        self.labels = labels
        self.perch_dim = perch_dim
        self.target_frames = target_frames
        self.augment = augment
        self.mixup_alpha = mixup_alpha
        self.sr = sr
        self.duration = duration

        # Keep all Perch embeddings in memory (26K x 1536 float32 is about 160 MB).
        # Oversampled entries repeat paths, so each file is read once.
        cache = {}
        for path in perch_emb_files:
            if path is not None and path not in cache:
                try:
                    cache[path] = np.load(path)
                except (OSError, ValueError, EOFError):
                    pass
        self.has_perch = [path in cache for path in perch_emb_files]
        self.perch_embs = [
            cache[path] if path in cache else np.zeros(perch_dim, dtype=np.float32)
            for path in perch_emb_files
        ]

    def __len__(self) -> int:
        return len(self.mel_files)

    def _load_mel(self, idx: int) -> np.ndarray:
        mel = np.load(self.mel_files[idx])
        n_frames = mel.shape[1]
        if n_frames > self.target_frames:
            # randint's upper bound is exclusive, so the very last offset is never drawn.
            # Kept as it was when bird_v17 was trained.
            start = np.random.randint(0, n_frames - self.target_frames)
            mel = mel[:, start : start + self.target_frames]
        return standardize(fix_frames(mel, self.target_frames))

    def _load_waveform(self, idx: int) -> np.ndarray:
        """A random 5 s crop of the cached waveform, zero-padded if the clip is shorter."""
        audio = np.load(self.raw_audio_files[idx])
        n_samples = int(self.duration * self.sr)
        if len(audio) >= n_samples:
            start = np.random.randint(0, len(audio) - n_samples + 1)
            return audio[start : start + n_samples]
        return np.pad(audio, (0, n_samples - len(audio)))

    def _waveform_to_mel(self, audio: np.ndarray) -> np.ndarray:
        return standardize(fix_frames(log_mel(audio), self.target_frames))

    def _mel(self, idx: int) -> np.ndarray:
        if self.raw_audio_files[idx] is not None:
            return self._waveform_to_mel(self._load_waveform(idx))
        return self._load_mel(idx)

    def __getitem__(self, idx: int):
        label = self.labels[idx].copy()
        perch_emb = self.perch_embs[idx].copy()
        has_perch = self.has_perch[idx]

        if self.augment and self.mixup_alpha > 0:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            lam = max(lam, 1 - lam)
            mix = np.random.randint(0, len(self.mel_files))

            if self.raw_audio_files[idx] is not None and self.raw_audio_files[mix] is not None:
                wave1 = self._load_waveform(idx)
                wave2 = self._load_waveform(mix)
                mel = self._waveform_to_mel(lam * wave1 + (1 - lam) * wave2)
            else:
                mel1 = self._mel(idx)
                mel2 = self._mel(mix)
                mel = lam * mel1 + (1 - lam) * mel2
            label = lam * label + (1 - lam) * self.labels[mix]

            # If only one of the pair has a Perch embedding, that one is the target as is.
            if self.has_perch[idx] and self.has_perch[mix]:
                perch_emb = lam * self.perch_embs[idx] + (1 - lam) * self.perch_embs[mix]
            elif self.has_perch[mix]:
                perch_emb = self.perch_embs[mix].copy()
            has_perch = self.has_perch[idx] or self.has_perch[mix]
        else:
            mel = self._mel(idx)

        if self.augment:
            spec_augment(mel)

        return (
            _to_image(mel),
            torch.tensor(label, dtype=torch.float32),
            torch.tensor(perch_emb, dtype=torch.float32),
            torch.tensor(has_perch, dtype=torch.bool),
        )


class SoundscapeMelDataset(Dataset):
    """Labelled 5 s soundscape windows, used for validation. Each item is (mel, label).

    labels_df has one row per window, with the columns filename, start ('HH:MM:SS') and
    primary_label (';'-separated species). Mels are computed from the audio on first use and,
    if cache_dir is set, saved there as '{filename}_{start_sec}.npy'.
    """

    def __init__(
        self,
        labels_df: pd.DataFrame,
        soundscape_dir: str | os.PathLike,
        species_to_idx: dict[str, int],
        *,
        cache_dir: str | os.PathLike | None = None,
        sr: int = SR,
        n_mels: int = N_MELS,
        hop_length: int = HOP_LENGTH,
        target_frames: int = TARGET_FRAMES,
    ):
        self.labels_df = labels_df.reset_index(drop=True)
        self.soundscape_dir = soundscape_dir
        self.species_to_idx = species_to_idx
        self.num_classes = len(species_to_idx)
        self.cache_dir = cache_dir
        self.sr = sr
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.target_frames = target_frames
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, idx: int):
        row = self.labels_df.iloc[idx]
        filename = row["filename"]
        start_sec = time_to_seconds(row["start"])

        if self.cache_dir:
            cache_file = os.path.join(self.cache_dir, f"{filename}_{start_sec}.npy")
            if os.path.exists(cache_file):
                mel = np.load(cache_file)
            else:
                mel = self._compute_mel(filename, start_sec)
                np.save(cache_file, mel)
        else:
            mel = self._compute_mel(filename, start_sec)
        mel = standardize(fix_frames(mel, self.target_frames))

        label = torch.zeros(self.num_classes, dtype=torch.float32)
        for species in split_labels(row["primary_label"]):
            if species in self.species_to_idx:
                label[self.species_to_idx[species]] = 1.0
        return _to_image(mel), label

    def _compute_mel(self, filename: str, start_sec: int) -> np.ndarray:
        path = os.path.join(self.soundscape_dir, filename)
        audio, _ = librosa.load(path, sr=self.sr, offset=start_sec, duration=DURATION)
        return log_mel(audio, sr=self.sr, n_mels=self.n_mels, hop_length=self.hop_length)
