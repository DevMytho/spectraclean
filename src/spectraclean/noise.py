"""Additive noise: generation, target-SNR scaling and PSD estimation.

References: ``docs/maths/sections/04_noise_model.tex``, Eq. (4.1) for the
additive model, Eq. (4.4) for the target-SNR scaling, and Eq. (4.6) for the
noise power spectral density estimate.

All randomness goes through a ``numpy.random.Generator`` built from an
explicit seed (AGENT.md rule 4).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from spectraclean import config
from spectraclean.stft import RealArray, stft

NoiseKind = str


def _generator(seed: int | None) -> np.random.Generator:
    """Return a seeded generator; ``None`` means fresh entropy."""
    return np.random.default_rng(seed)


def white_noise(n: int, sigma: float = 1.0, *, seed: int | None = None) -> RealArray:
    """Zero-mean white Gaussian noise of length ``n`` and standard deviation ``sigma``."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    return _generator(seed).normal(0.0, sigma, size=n)


def pink_noise(n: int, sigma: float = 1.0, *, seed: int | None = None) -> RealArray:
    """Zero-mean pink noise of length ``n``, standard deviation ``sigma``.

    Pink noise has power proportional to ``1 / f``. A white draw is shaped in
    the frequency domain by ``1 / sqrt(f)``, then rescaled to ``sigma``.
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        white = _generator(seed).normal(0.0, 1.0, size=n)
        spectrum = np.fft.rfft(white)
        frequencies = np.arange(spectrum.size, dtype=np.float64)
        frequencies[0] = 1.0  # keep the DC bin finite
        shaped = np.fft.irfft(spectrum / np.sqrt(frequencies), n=n)
    shaped -= shaped.mean()
    scale = np.sqrt(np.mean(shaped * shaped))
    if scale > 0.0:
        shaped *= sigma / scale
    return np.asarray(shaped, dtype=np.float64)


def generate_noise(
    n: int,
    kind: NoiseKind = "white",
    *,
    noise: npt.ArrayLike | None = None,
    seed: int | None = None,
) -> RealArray:
    """Return ``n`` samples of the requested noise kind.

    ``kind="file"`` (or ``"sample"``) uses the supplied ``noise`` array,
    tiled and cropped to length ``n``. ``kind`` is ``"white"`` or ``"pink"``
    otherwise.
    """
    if kind in {"file", "sample"}:
        if noise is None:
            raise ValueError("kind='file' needs a noise array")
        source = np.asarray(noise, dtype=np.float64).ravel()
        if source.size == 0:
            raise ValueError("the noise array is empty")
        repeats = -(-n // source.size)
        return np.asarray(np.tile(source, repeats)[:n], dtype=np.float64)
    if kind == "white":
        return white_noise(n, seed=seed)
    if kind == "pink":
        return pink_noise(n, seed=seed)
    raise ValueError(f"unknown noise kind {kind!r}; choose white, pink or file")


def add_noise(
    clean: npt.ArrayLike,
    snr_db: float,
    kind: NoiseKind = "white",
    *,
    noise: npt.ArrayLike | None = None,
    seed: int | None = None,
) -> tuple[RealArray, RealArray]:
    """Add noise at an exact target SNR, Eq. (4.4).

    Args:
        clean: clean signal, shape ``(n_samples,)``.
        snr_db: target signal-to-noise ratio in decibels.
        kind: ``"white"``, ``"pink"``, or ``"file"`` with ``noise``.
        noise: raw noise samples, used when ``kind="file"``.
        seed: seed for the random draw.

    Returns:
        ``(noisy, scaled_noise)`` where ``noisy = clean + scaled_noise`` and
        the global SNR equals ``snr_db`` exactly (up to floating point).
    """
    signal = np.asarray(clean, dtype=np.float64).ravel()
    if signal.size == 0:
        raise ValueError("clean signal is empty")
    raw = generate_noise(signal.size, kind, noise=noise, seed=seed)

    signal_power = float(np.sum(signal * signal))
    noise_power = float(np.sum(raw * raw))
    if signal_power == 0.0:
        raise ValueError("clean signal is all zeros; SNR is undefined")
    if noise_power == 0.0:
        raise ValueError("noise draw is all zeros; SNR is undefined")
    gain = np.sqrt(signal_power / (noise_power * 10.0 ** (snr_db / 10.0)))
    scaled = raw * gain
    return signal + scaled, scaled


def estimate_noise_psd(
    noise_profile: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: str = config.WINDOW,
) -> RealArray:
    """Average noise power per frequency bin, Eq. (4.6).

    ``noise_profile`` holds time-domain samples that contain noise only. The
    result is ``lambda_d[k]``, the mean of ``|Y[k, m]|^2`` over the profile
    frames.

    Raises:
        ValueError: if the profile is empty.
    """
    profile = np.asarray(noise_profile, dtype=np.float64).ravel()
    if profile.size == 0:
        raise ValueError("noise profile is empty")
    spectrum = stft(profile, n_fft, hop, window)
    return np.asarray(np.mean(np.abs(spectrum) ** 2, axis=1), dtype=np.float64)
