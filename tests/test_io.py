"""WAV loading and saving, plus the ``Audio`` container."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from spectraclean.io import Audio, load_audio, resample, save_audio


def test_save_load_round_trip(tmp_path: Path) -> None:
    t = np.arange(1600) / 16000.0
    samples = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    path = tmp_path / "tone.wav"
    save_audio(path, samples, 16000)
    loaded = load_audio(path)
    assert loaded.sample_rate == 16000
    assert loaded.samples.shape == samples.shape
    np.testing.assert_allclose(loaded.samples, samples, atol=1.0 / 32768.0)


def test_load_resamples(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    save_audio(path, np.zeros(1600), 16000)
    loaded = load_audio(path, sr=8000)
    assert loaded.sample_rate == 8000
    assert loaded.samples.size == 800


def test_stereo_is_mixed_to_mono(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    left = (0.5 * np.sin(2 * np.pi * 240.0 * np.arange(800) / 8000.0) * 32767).astype("<i2")
    right = np.zeros(800, dtype="<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(np.stack([left, right], axis=1).tobytes())
    loaded = load_audio(path)
    np.testing.assert_allclose(loaded.samples, left / 32768.0 / 2.0, atol=1e-6)


def test_missing_file_raises_oserror(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="not found"):
        load_audio(tmp_path / "missing.wav")


def test_audio_validates_fields() -> None:
    with pytest.raises(ValueError):
        Audio(samples=np.zeros((2, 2)), sample_rate=16000)
    with pytest.raises(ValueError):
        Audio(samples=np.zeros(4), sample_rate=0)
    assert Audio(samples=np.zeros(16000), sample_rate=16000).duration == pytest.approx(1.0)


def test_resample_keeps_duration() -> None:
    x = np.sin(2 * np.pi * 100.0 * np.arange(1600) / 16000.0)
    y = resample(x, 16000, 8000)
    assert y.size == 800
    with pytest.raises(ValueError):
        resample(x, 0, 8000)
