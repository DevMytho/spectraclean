"""Block-wise denoising: crossfade weights, file length and result quality."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectraclean.io import load_audio, save_audio
from spectraclean.metrics import snr_db
from spectraclean.noise import add_noise
from spectraclean.pipeline import denoise
from spectraclean.stream import crossfade_weights, denoise_blocks, denoise_file


def test_crossfade_weights_are_a_partition_of_unity() -> None:
    length, fade = 1000, 250
    first = crossfade_weights(length, fade, first=True, last=False)
    second = crossfade_weights(length, fade, first=False, last=False)
    third = crossfade_weights(length, fade, first=False, last=True)

    assert first[0] == 1.0
    assert third[-1] == 1.0
    overlap = slice(length - fade, length)
    np.testing.assert_allclose(first[overlap] + second[:fade], 1.0)
    np.testing.assert_allclose(second[overlap] + third[:fade], 1.0)


def test_crossfade_weights_reject_bad_arguments() -> None:
    with pytest.raises(ValueError):
        crossfade_weights(0, 0, first=True, last=True)
    with pytest.raises(ValueError):
        crossfade_weights(10, 11, first=True, last=True)


def test_denoise_blocks_rebuilds_the_input_length(sample_rate: int) -> None:
    rng = np.random.default_rng(0)
    signal = 0.2 * rng.normal(size=sample_rate * 2)
    block, fade = 4000, 1000
    blocks = [signal[i : i + 1500] for i in range(0, signal.size, 1500)]
    out = np.concatenate(
        list(
            denoise_blocks(
                blocks,
                sample_rate,
                "bandpass",
                block_samples=block,
                fade_samples=fade,
            )
        )
    )
    assert out.size == signal.size
    assert np.all(np.isfinite(out))


def test_denoise_file_matches_the_whole_file_closely(tmp_path: Path, sample_rate: int) -> None:
    t = np.arange(sample_rate * 6) / sample_rate
    gate = ((t % 1.0) < 0.6).astype(np.float64)
    clean = gate * (0.3 * np.sin(2 * np.pi * 500.0 * t) + 0.2 * np.sin(2 * np.pi * 1400.0 * t))
    noisy, noise = add_noise(clean, 5.0, seed=2)
    source = tmp_path / "noisy.wav"
    target = tmp_path / "clean.wav"
    save_audio(source, noisy, sample_rate)
    profile = noise[: sample_rate // 2]

    written, rate = denoise_file(
        source,
        target,
        "wiener",
        noise_profile=profile,
        block_seconds=2.0,
        overlap_seconds=0.5,
    )
    streamed = load_audio(target).samples
    whole = denoise(noisy, sample_rate, "wiener", noise_profile=profile)

    assert rate == sample_rate
    assert written == noisy.size
    assert streamed.size == noisy.size
    assert snr_db(whole, streamed) > 20.0
    assert snr_db(clean, streamed) > snr_db(clean, noisy)


def test_denoise_file_validates_the_block_arguments(tmp_path: Path) -> None:
    path = tmp_path / "x.wav"
    save_audio(path, np.zeros(1000), 8000)
    with pytest.raises(ValueError):
        denoise_file(path, tmp_path / "y.wav", block_seconds=0.0)
    with pytest.raises(ValueError):
        denoise_file(path, tmp_path / "y.wav", block_seconds=1.0, overlap_seconds=1.0)
