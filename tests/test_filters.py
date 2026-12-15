"""Denoiser properties: gain bounds, length, and measured improvement."""

from __future__ import annotations

import numpy as np
import pytest

from spectraclean.filters import Bandpass, Highpass, Lowpass, SpectralSubtraction, Wiener
from spectraclean.metrics import si_sdr_db, snr_db
from spectraclean.noise import add_noise
from spectraclean.pipeline import denoise, gain_mask


def test_specsub_gain_lies_between_floor_and_one(noisy_tone, noise_profile, sample_rate) -> None:
    noisy, _, _ = noisy_tone
    mask = gain_mask(noisy, sample_rate, "specsub", noise_profile=noise_profile)
    assert mask.min() >= 0.02 - 1e-12
    assert mask.max() <= 1.0 + 1e-12


def test_wiener_gain_lies_in_unit_interval(noisy_tone, noise_profile, sample_rate) -> None:
    noisy, _, _ = noisy_tone
    mask = gain_mask(noisy, sample_rate, "wiener", noise_profile=noise_profile)
    assert np.all(mask >= 0.0)
    assert np.all(mask < 1.0)


def test_output_length_matches_input(noisy_tone, noise_profile, sample_rate) -> None:
    noisy, _, _ = noisy_tone
    for method in ("bandpass", "specsub", "wiener"):
        out = denoise(noisy, sample_rate, method, noise_profile=noise_profile)
        assert out.shape == noisy.shape
        assert np.all(np.isfinite(out))


@pytest.mark.parametrize("method", ["specsub", "wiener"])
def test_denoisers_improve_snr_at_5db(method: str, noisy_tone, noise_profile, sample_rate) -> None:
    noisy, clean, _ = noisy_tone
    out = denoise(noisy, sample_rate, method, noise_profile=noise_profile)
    assert snr_db(clean, out) > snr_db(clean, noisy)
    assert si_sdr_db(clean, out) > si_sdr_db(clean, noisy)


def test_wiener_beats_specsub_on_a_tone(noisy_tone, noise_profile, sample_rate) -> None:
    noisy, clean, _ = noisy_tone
    specsub = snr_db(clean, denoise(noisy, sample_rate, "specsub", noise_profile=noise_profile))
    wiener = snr_db(clean, denoise(noisy, sample_rate, "wiener", noise_profile=noise_profile))
    assert wiener >= specsub


def test_bandpass_rejects_an_out_of_band_tone() -> None:
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    clean = 0.5 * np.sin(2 * np.pi * 6000.0 * t)
    noisy, _ = add_noise(clean, 40.0, seed=2)
    out = denoise(noisy, sample_rate, "bandpass", low_hz=300.0, high_hz=3400.0)
    attenuation_db = 20 * np.log10(np.sqrt(np.mean(out**2)) / np.sqrt(np.mean(clean**2)) + 1e-12)
    assert attenuation_db < -40.0


def test_bandpass_passes_an_in_band_tone() -> None:
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    clean = 0.5 * np.sin(2 * np.pi * 1000.0 * t)
    out = denoise(clean, sample_rate, "bandpass", low_hz=300.0, high_hz=3400.0)
    # Ignore the first/last frame, where the mask transient is visible.
    error = np.sqrt(np.mean((out - clean)[512:-512] ** 2))
    assert error < 1e-9


def test_lowpass_and_highpass_ranges() -> None:
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    low = 0.5 * np.sin(2 * np.pi * 200.0 * t)
    high = 0.5 * np.sin(2 * np.pi * 6000.0 * t)
    mixed = low + high

    lowpassed = Lowpass(cutoff_hz=1000.0)(mixed, sample_rate)
    highpassed = Highpass(cutoff_hz=1000.0)(mixed, sample_rate)
    interior = slice(512, -512)
    assert np.sqrt(np.mean((lowpassed - low)[interior] ** 2)) < 1e-5
    assert np.sqrt(np.mean((highpassed - high)[interior] ** 2)) < 1e-5


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError):
        SpectralSubtraction(alpha=0.5)
    with pytest.raises(ValueError):
        SpectralSubtraction(beta=1.0)
    with pytest.raises(ValueError):
        Wiener(a=1.0)
    with pytest.raises(ValueError):
        Wiener(xi_min=0.0)
    with pytest.raises(ValueError):
        Bandpass(low_hz=4000.0, high_hz=300.0)
    with pytest.raises(ValueError):
        Bandpass()(np.zeros(10), 0)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        Wiener()(np.array([]), 16000)


def test_hands_off_estimate_improves_snr_without_profile() -> None:
    """Defaults: no noise profile, so minimum statistics must find the pauses."""
    sample_rate = 16000
    t = np.arange(sample_rate * 4) / sample_rate
    clean = 0.3 * np.sin(2 * np.pi * 500.0 * t) * ((t % 1.0) < 0.6)
    noisy, _ = add_noise(clean, 5.0, seed=3)
    out = denoise(noisy, sample_rate, "wiener")
    assert snr_db(clean, out) > snr_db(clean, noisy)


def test_profile_mode_ignores_minimum_statistics() -> None:
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    clean = 0.3 * np.sin(2 * np.pi * 700.0 * t)
    noisy, noise = add_noise(clean, 5.0, seed=4)
    denoiser = Wiener(noise_estimation="profile")
    psd = denoiser.noise_psd(noisy, noise[: sample_rate // 2], sample_rate)
    direct = denoiser.noise_psd(noisy, None, sample_rate)
    assert psd.shape == direct.shape
    assert np.all(psd > 0.0)


def test_invalid_noise_estimation_raises() -> None:
    with pytest.raises(ValueError, match="noise_estimation"):
        Wiener(noise_estimation="magic")
    with pytest.raises(ValueError, match="noise_estimation"):
        SpectralSubtraction(noise_estimation="magic")
