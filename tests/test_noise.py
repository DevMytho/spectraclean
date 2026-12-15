"""Noise generation, exact target SNR, and the PSD estimate."""

from __future__ import annotations

import numpy as np
import pytest

from spectraclean.noise import (
    add_noise,
    estimate_noise_psd,
    estimate_noise_psd_min_stats,
    generate_noise,
    pink_noise,
    smoothed_power,
    white_noise,
)
from spectraclean.stft import hann


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 5.0, 10.0])
@pytest.mark.parametrize("kind", ["white", "pink"])
def test_add_noise_hits_target_snr(snr_db: float, kind: str) -> None:
    rng = np.random.default_rng(0)
    clean = rng.normal(size=8000)
    noisy, noise = add_noise(clean, snr_db, kind=kind, seed=3)
    achieved = 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))
    assert achieved == pytest.approx(snr_db, abs=1e-9)
    np.testing.assert_allclose(noisy, clean + noise, atol=1e-15)


def test_same_seed_gives_identical_noise() -> None:
    np.testing.assert_array_equal(white_noise(100, seed=7), white_noise(100, seed=7))
    np.testing.assert_array_equal(pink_noise(100, seed=7), pink_noise(100, seed=7))


def test_white_noise_statistics() -> None:
    noise = white_noise(200_000, sigma=0.1, seed=4)
    assert abs(float(np.mean(noise))) < 1e-3
    assert float(np.std(noise)) == pytest.approx(0.1, abs=1e-3)


def test_pink_noise_is_louder_at_low_frequencies() -> None:
    noise = pink_noise(4096, seed=5)
    spectrum = np.abs(np.fft.rfft(noise)) ** 2
    assert np.mean(spectrum[1:8]) > 5 * np.mean(spectrum[-8:])


def test_file_noise_is_tiled() -> None:
    source = np.array([1.0, 2.0, 3.0])
    noise = generate_noise(7, "file", noise=source)
    np.testing.assert_array_equal(noise, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0])


def test_unknown_kind_raises() -> None:
    with pytest.raises(ValueError, match="unknown noise kind"):
        generate_noise(10, "brown")


def test_empty_profile_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        estimate_noise_psd([])


def test_min_stats_psd_matches_theory_without_a_lead() -> None:
    """Eq. (4.8)-(4.10): the hands-off estimate is unbiased for white noise."""
    sigma = 0.2
    noise = white_noise(16000 * 4, sigma=sigma, seed=8)
    psd = estimate_noise_psd_min_stats(noise, 512, 128, sample_rate=16000)
    expected = sigma**2 * np.sum(hann(512) ** 2)
    assert 10 * np.log10(np.median(psd) / expected) == pytest.approx(0.0, abs=2.0)


def test_min_stats_uses_pauses() -> None:
    """A silent gap makes the estimate close to the true noise floor."""
    sample_rate = 16000
    t = np.arange(sample_rate * 3, dtype=np.float64) / sample_rate
    tone = 0.4 * np.sin(2 * np.pi * 500.0 * t)
    gate = ((t % 1.0) < 0.6).astype(np.float64)
    clean = tone * gate
    noisy, noise = add_noise(clean, 5.0, seed=11)
    estimate = estimate_noise_psd_min_stats(noisy, 512, 128, sample_rate=sample_rate)
    reference = estimate_noise_psd(noise, 512, 128)
    assert 10 * np.log10(np.median(estimate) / np.median(reference)) == pytest.approx(0.0, abs=4.0)


def test_min_stats_rejects_bad_arguments() -> None:
    noise = white_noise(4000, seed=0)
    with pytest.raises(ValueError, match="bias"):
        estimate_noise_psd_min_stats(noise, bias=0.5)
    with pytest.raises(ValueError, match="quiet_percentile"):
        estimate_noise_psd_min_stats(noise, quiet_percentile=60.0)


def test_smoothed_power_validates_and_shapes() -> None:
    noise = white_noise(4000, seed=1)
    smoothed = smoothed_power(noise, 512, 128)
    assert smoothed.shape == (257, smoothed.shape[1])
    assert np.all(smoothed > 0.0)
    with pytest.raises(ValueError):
        smoothed_power(noise, smoothing=1.0)


def test_white_noise_psd_matches_theory() -> None:
    sigma = 0.2
    noise = white_noise(80_000, sigma=sigma, seed=6)
    psd = estimate_noise_psd(noise, 512, 128)
    expected = sigma**2 * np.sum(hann(512) ** 2)
    assert np.median(psd) == pytest.approx(expected, rel=0.05)
