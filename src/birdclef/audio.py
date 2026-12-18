"""Log-mel features for 5-second windows of 32 kHz audio.

The competition scores every 5 s window of a soundscape. The CNN sees each window as a
128-bin log-mel spectrogram (n_fft 2048, hop 512), cut to 312 frames.
"""

import librosa
import numpy as np

SR = 32_000  # sample rate of all competition audio
DURATION = 5.0  # seconds per scored window
WINDOW_SAMPLES = int(SR * DURATION)  # 160,000
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
TARGET_FRAMES = int(DURATION * SR / HOP_LENGTH)  # 312


def log_mel(
    audio: np.ndarray, sr: int = SR, n_mels: int = N_MELS, hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """Mel power spectrogram in dB relative to its loudest bin, shape (n_mels, frames).

    The loudest bin is 0 dB and everything is floored at -80 dB.
    """
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=N_FFT, hop_length=hop_length, n_mels=n_mels
    )
    return librosa.power_to_db(mel, ref=np.max)


def fix_frames(mel: np.ndarray, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    """Zero-pad or truncate the time axis of a (n_mels, frames) array to target_frames."""
    n_frames = mel.shape[1]
    if n_frames < target_frames:
        return np.pad(mel, ((0, 0), (0, target_frames - n_frames)), mode="constant")
    return mel[:, :target_frames]


def standardize(mel: np.ndarray) -> np.ndarray:
    """Scale each mel bin to zero mean and unit variance over time."""
    return (mel - mel.mean(axis=1, keepdims=True)) / (mel.std(axis=1, keepdims=True) + 1e-6)
