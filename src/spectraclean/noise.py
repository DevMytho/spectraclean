"""Additive noise: generation, target-SNR scaling and PSD estimation.

References: ``docs/maths/sections/04_noise_model.tex``, Eq. (4.1) for the
additive model, Eq. (4.4) for the target-SNR scaling, Eq. (4.6) for the
noise power spectral density from a noise-only profile, and Eqs. (4.7)-(4.10)
for the minimum-statistics estimate that needs no noise-only region.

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


def smoothed_power(
    noisy: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: str = config.WINDOW,
    *,
    smoothing: float = config.NOISE_SMOOTHING,
) -> RealArray:
    """Time-frequency smoothed periodogram, Eq. (4.7).

    ``P[k, m] = smoothing * P[k, m-1] + (1 - smoothing) * |Y[k, m]|^2``, with
    the first frame taken as is. Smoothing trades variance for lag.
    """
    if not 0.0 <= smoothing < 1.0:
        raise ValueError(f"smoothing must lie in [0, 1), got {smoothing}")
    power = np.abs(stft(noisy, n_fft, hop, window)) ** 2
    smoothed = np.empty_like(power)
    smoothed[:, 0] = power[:, 0]
    for m in range(1, power.shape[1]):
        smoothed[:, m] = smoothing * smoothed[:, m - 1] + (1.0 - smoothing) * power[:, m]
    return smoothed


def estimate_noise_psd_min_stats(
    noisy: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: str = config.WINDOW,
    *,
    sample_rate: int = config.SAMPLE_RATE,
    bias: float = config.NOISE_MIN_BIAS,
    smoothing: float = config.NOISE_SMOOTHING,
    quiet_percentile: float = config.NOISE_QUIET_PERCENTILE,
) -> RealArray:
    """Noise PSD from minimum statistics, Eqs. (4.8)-(4.10).

    No noise-only region is needed. The power is smoothed in time (Eq. 4.7)
    and a low quantile over time is taken per bin (Eq. 4.8). Inside a speech
    pause that quantile is the noise; the ``bias`` factor undoes its downward
    bias (Eq. 4.9). A quantile, rather than a single minimum, is used so that
    a few unlucky frames cannot drive the estimate to zero.

    This assumes the signal pauses. A continuous tone or sustained note has no
    quiet frames, so the estimate then includes signal; give a noise-only
    profile (Eq. 4.6) in that case.
    """
    if bias < 1.0:
        raise ValueError(f"bias must be at least 1, got {bias}")
    if not 0.0 <= quiet_percentile <= 50.0:
        raise ValueError(f"quiet_percentile must lie in [0, 50], got {quiet_percentile}")
    del sample_rate  # the quantile works per frame, so no time scale is needed

    power = smoothed_power(noisy, n_fft, hop, window, smoothing=smoothing)
    estimate = bias * np.percentile(power, quiet_percentile, axis=1)
    return np.asarray(np.maximum(estimate, config.EPS), dtype=np.float64)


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
