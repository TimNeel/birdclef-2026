import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from birdclef.audio import N_MELS, SR, TARGET_FRAMES, standardize
from birdclef.data import (
    SoundscapeMelDataset,
    TrainMelDataset,
    secondary_labels,
    spec_augment,
    split_labels,
    time_to_seconds,
)

N_CLASSES, PERCH_DIM = 4, 8


def test_time_to_seconds():
    assert time_to_seconds("00:00:05") == 5
    assert time_to_seconds("01:02:03") == 3723


def test_split_labels():
    assert split_labels("22961") == ["22961"]
    assert split_labels(" 22961 ;; 23158 ") == ["22961", "23158"]


def test_secondary_labels():
    assert secondary_labels("['22961', '23158']") == ["22961", "23158"]
    assert secondary_labels("[]") == []
    assert secondary_labels(float("nan")) == []
    assert secondary_labels("not a list") == []


@pytest.mark.parametrize("seed", range(10))
def test_spec_augment_zeroes_bands_and_spans_in_place(seed):
    np.random.seed(seed)
    mel = np.ones((N_MELS, TARGET_FRAMES))
    assert spec_augment(mel) is mel
    assert 5 <= (mel == 0).all(axis=1).sum() <= 2 * 19
    assert 10 <= (mel == 0).all(axis=0).sum() <= 2 * 39
    assert set(np.unique(mel)) == {0.0, 1.0}


@pytest.fixture
def train_entries(tmp_path):
    """Two train_audio entries (mel and waveform) and two soundscape entries (mel only).

    Entries 0 and 2 have a Perch embedding; entry 3's embedding file is unreadable.
    """
    rng = np.random.default_rng(0)
    mel_files, raw_files, emb_files, labels = [], [], [], []
    for i in range(4):
        mel_files.append(tmp_path / f"mel{i}.npy")
        np.save(mel_files[-1], rng.normal(size=(N_MELS, 400)).astype(np.float32))
        if i < 2:
            raw_files.append(tmp_path / f"wav{i}.npy")
            np.save(raw_files[-1], rng.normal(size=6 * SR).astype(np.float32))
        else:
            raw_files.append(None)
        emb_files.append(tmp_path / f"emb{i}.npy" if i != 1 else None)
        labels.append(np.eye(N_CLASSES, dtype=np.float32)[i])
    for i in (0, 2):
        np.save(emb_files[i], rng.normal(size=PERCH_DIM).astype(np.float32))
    emb_files[3].write_bytes(b"not numpy")
    return mel_files, raw_files, emb_files, labels


def test_train_items_without_augmentation(train_entries):
    mel_files, raw_files, emb_files, labels = train_entries
    dataset = TrainMelDataset(*train_entries, perch_dim=PERCH_DIM, augment=False)
    assert len(dataset) == 4
    assert dataset.has_perch == [True, False, True, False]
    for i in range(4):
        mel, label, emb, has_perch = dataset[i]
        assert mel.shape == (3, N_MELS, TARGET_FRAMES)
        assert torch.equal(mel[0], mel[2])
        assert torch.equal(label, torch.from_numpy(labels[i]))
        assert bool(has_perch) == dataset.has_perch[i]
        expected = np.load(emb_files[i]) if has_perch else np.zeros(PERCH_DIM)
        np.testing.assert_array_equal(emb.numpy(), expected)


def test_soundscape_entries_crop_the_cached_mel(train_entries):
    mel_files = train_entries[0]
    dataset = TrainMelDataset(*train_entries, perch_dim=PERCH_DIM, augment=False)
    np.random.seed(0)
    mel = dataset[2][0][0].numpy()
    np.random.seed(0)
    start = np.random.randint(0, 400 - TARGET_FRAMES)
    cached = np.load(mel_files[2])[:, start : start + TARGET_FRAMES]
    np.testing.assert_allclose(mel, standardize(cached), atol=1e-6)


@pytest.mark.parametrize("seed", range(8))
def test_mixup_blends_labels_and_perch_flags(train_entries, seed):
    dataset = TrainMelDataset(*train_entries, perch_dim=PERCH_DIM, augment=True)
    np.random.seed(seed)
    for i in range(4):
        mel, label, emb, has_perch = dataset[i]
        assert mel.shape == (3, N_MELS, TARGET_FRAMES)
        assert label.sum() == pytest.approx(1.0)
        assert label[i] >= 0.5
        assert bool(has_perch) == bool(emb.any())


@pytest.fixture
def soundscape(tmp_path):
    """A 12 s recording with two labelled windows."""
    audio = np.random.default_rng(0).normal(scale=0.1, size=12 * SR).astype(np.float32)
    sf.write(tmp_path / "sc.wav", audio, SR)
    labels = pd.DataFrame(
        {
            "filename": ["sc.wav", "sc.wav"],
            "start": ["00:00:00", "00:00:05"],
            "primary_label": ["a;b", "c;unknown"],
        }
    )
    return tmp_path, labels


SPECIES = {"a": 0, "b": 1, "c": 2}


def test_soundscape_items(soundscape):
    root, labels = soundscape
    dataset = SoundscapeMelDataset(labels, root, SPECIES)
    mel, label = dataset[0]
    assert mel.shape == (3, N_MELS, TARGET_FRAMES)
    assert label.tolist() == [1.0, 1.0, 0.0]
    assert dataset[1][1].tolist() == [0.0, 0.0, 1.0]


def test_soundscape_mels_are_cached(soundscape):
    root, labels = soundscape
    cache = root / "cache"
    dataset = SoundscapeMelDataset(labels, root, SPECIES, cache_dir=cache)
    computed = dataset[1][0]
    cache_file = cache / "sc.wav_5.npy"
    assert cache_file.exists()
    assert torch.equal(dataset[1][0], computed)

    # A different array in the cache file shows the next read comes from the cache.
    replacement = np.random.default_rng(1).normal(size=(N_MELS, 313)).astype(np.float32)
    np.save(cache_file, replacement)
    expected = standardize(replacement[:, :TARGET_FRAMES])
    np.testing.assert_allclose(dataset[1][0][0].numpy(), expected, atol=1e-6)
