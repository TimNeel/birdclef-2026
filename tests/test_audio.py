import librosa
import numpy as np

from birdclef.audio import (
    HOP_LENGTH,
    N_MELS,
    SR,
    TARGET_FRAMES,
    WINDOW_SAMPLES,
    fix_frames,
    log_mel,
    standardize,
)


def test_window_constants():
    assert WINDOW_SAMPLES == 160_000
    assert TARGET_FRAMES == 312


def test_log_mel_shape_and_range():
    audio = np.random.default_rng(0).normal(size=WINDOW_SAMPLES).astype(np.float32)
    mel = log_mel(audio)
    assert mel.shape == (N_MELS, 1 + WINDOW_SAMPLES // HOP_LENGTH)
    assert mel.max() == 0.0
    assert mel.min() >= -80.0


def test_log_mel_puts_a_tone_in_the_right_bin():
    t = np.arange(WINDOW_SAMPLES) / SR
    mel = log_mel(np.sin(2 * np.pi * 2000 * t).astype(np.float32))
    centres = librosa.mel_frequencies(n_mels=N_MELS + 2, fmax=SR / 2)[1:-1]
    expected = np.abs(centres - 2000).argmin()
    assert abs(int(mel.mean(axis=1).argmax()) - expected) <= 1


def test_fix_frames_pads_with_zeros():
    out = fix_frames(np.ones((N_MELS, 100)))
    assert out.shape == (N_MELS, TARGET_FRAMES)
    assert out[:, :100].all()
    assert not out[:, 100:].any()


def test_fix_frames_keeps_the_first_frames():
    mel = np.tile(np.arange(400), (N_MELS, 1))
    out = fix_frames(mel)
    assert out.shape == (N_MELS, TARGET_FRAMES)
    assert out[0, -1] == TARGET_FRAMES - 1


def test_standardize_each_bin():
    mel = np.random.default_rng(0).normal(5, 3, size=(N_MELS, TARGET_FRAMES))
    out = standardize(mel)
    np.testing.assert_allclose(out.mean(axis=1), 0, atol=1e-9)
    np.testing.assert_allclose(out.std(axis=1), 1, atol=1e-6)
