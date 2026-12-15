"""Audio loading and saving, plus the ``Audio`` container."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from spectraclean.io import (
    Audio,
    WavWriter,
    iter_wav_blocks,
    load_audio,
    load_region,
    normalize_peak,
    resample,
    save_audio,
)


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


def test_load_mp3_via_ffmpeg(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    t = np.arange(8000) / 8000.0
    samples = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    wav_path = tmp_path / "tone.wav"
    save_audio(wav_path, samples, 8000)
    mp3_path = tmp_path / "tone.mp3"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav_path), str(mp3_path)],
        check=True,
    )

    loaded = load_audio(mp3_path)
    assert loaded.sample_rate == 8000
    assert abs(loaded.samples.size - samples.size) <= 2 * 1152  # MP3 frame padding
    error = loaded.samples[:2000] - samples[:2000]
    assert float(np.max(np.abs(error))) < 0.1


def test_unreadable_compressed_file_raises_oserror(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"not audio")
    with pytest.raises(OSError, match="ffmpeg could not decode"):
        load_audio(path)


def test_resample_preserves_a_tone(tmp_path: Path) -> None:
    """Polyphase resampling keeps the frequency and roughly the amplitude."""
    source_rate = 44100
    t = np.arange(source_rate) / source_rate
    signal = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    resampled = resample(signal, source_rate, 16000)
    assert resampled.size == pytest.approx(16000, abs=2)
    spectrum = np.abs(np.fft.rfft(resampled))
    peak_bin = int(np.argmax(spectrum))
    peak_hz = peak_bin * 16000 / resampled.size
    assert peak_hz == pytest.approx(440.0, abs=2.0)
    assert np.max(np.abs(resampled[200:-200])) == pytest.approx(0.5, abs=0.02)


def test_wav_blocks_rebuild_the_file(tmp_path: Path) -> None:
    signal = np.linspace(-0.5, 0.5, 1001)
    path = tmp_path / "blocks.wav"
    save_audio(path, signal, 8000)
    blocks = list(iter_wav_blocks(path, 256))
    assert [block.size for block in blocks] == [256, 256, 256, 233]
    np.testing.assert_allclose(np.concatenate(blocks), signal, atol=1.0 / 32768.0)


def test_wav_writer_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "written.wav"
    with WavWriter(path, 8000) as writer:
        writer.write(np.zeros(100))
        writer.write(np.full(50, 0.5))
    audio = load_audio(path)
    assert audio.samples.size == 150
    assert audio.sample_rate == 8000
    assert audio.samples[0] == 0.0
    assert audio.samples[-1] == pytest.approx(0.5, abs=1e-4)


def test_load_region_reads_only_the_requested_part(tmp_path: Path) -> None:
    sample_rate = 8000
    t = np.arange(sample_rate) / sample_rate
    signal = 0.4 * np.sin(2 * np.pi * 400.0 * t)
    path = tmp_path / "region.wav"
    save_audio(path, signal, sample_rate)
    region = load_region(path, 0.25, 0.5)
    assert region.sample_rate == sample_rate
    assert region.samples.size == sample_rate // 4
    np.testing.assert_allclose(
        region.samples, signal[sample_rate // 4 : sample_rate // 2], atol=1e-4
    )
    resampled = load_region(path, 0.0, 1.0, sr=4000)
    assert resampled.sample_rate == 4000
    assert resampled.samples.size == pytest.approx(4000, abs=2)
    with pytest.raises(ValueError):
        load_region(path, 0.5, 0.25)


def test_normalize_peak() -> None:
    signal = np.array([0.2, -0.4, 0.1])
    normalized = normalize_peak(signal, peak=0.5)
    np.testing.assert_allclose(np.max(np.abs(normalized)), 0.5)
    np.testing.assert_allclose(normalize_peak(np.zeros(4)), np.zeros(4))
    with pytest.raises(ValueError):
        normalize_peak(signal, peak=0.0)


def test_resample_keeps_duration() -> None:
    x = np.sin(2 * np.pi * 100.0 * np.arange(1600) / 16000.0)
    y = resample(x, 16000, 8000)
    assert y.size == 800
    with pytest.raises(ValueError):
        resample(x, 0, 8000)
