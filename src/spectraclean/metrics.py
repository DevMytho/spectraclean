"""Objective evaluation metrics.

References: ``docs/maths/sections/07_evaluation.tex``. SNR is Eq. (7.1),
SNR improvement Eq. (7.2), SI-SDR Eq. (7.3) and log-spectral distance
Eq. (7.4).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from spectraclean import config
from spectraclean.stft import stft


def _pair(
    reference: npt.ArrayLike, estimate: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return two equal-length float64 arrays, or raise a clear error."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    est = np.asarray(estimate, dtype=np.float64).ravel()
    if ref.size != est.size:
        raise ValueError(f"length mismatch: reference {ref.size}, estimate {est.size}")
    if ref.size == 0:
        raise ValueError("signals are empty")
    return ref, est


def snr_db(clean: npt.ArrayLike, estimate: npt.ArrayLike) -> float:
    """SNR of ``estimate`` against ``clean`` in decibels, Eq. (7.1).

    Returns ``inf`` when the estimate is exact and ``-inf`` when the clean
    signal is silent.
    """
    ref, est = _pair(clean, estimate)
    signal_power = float(np.sum(ref * ref))
    error_power = float(np.sum((ref - est) ** 2))
    if error_power == 0.0:
        return float("inf")
    if signal_power == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(signal_power / error_power))


def snr_improvement_db(
    clean: npt.ArrayLike, noisy: npt.ArrayLike, estimate: npt.ArrayLike
) -> float:
    """Improvement in SNR, Eq. (7.2): ``SNR(clean, estimate) - SNR(clean, noisy)``."""
    return snr_db(clean, estimate) - snr_db(clean, noisy)


def si_sdr_db(clean: npt.ArrayLike, estimate: npt.ArrayLike) -> float:
    """Scale-invariant signal-to-distortion ratio in decibels, Eq. (7.3)."""
    ref, est = _pair(clean, estimate)
    reference_power = float(np.dot(ref, ref))
    if reference_power == 0.0:
        return float("-inf")
    alpha = float(np.dot(est, ref) / reference_power)
    target = alpha * ref
    residual = est - target
    target_power = float(np.dot(target, target))
    residual_power = float(np.dot(residual, residual))
    if residual_power == 0.0:
        return float("inf")
    if target_power == 0.0:
        return float("-inf")
    return float(10.0 * np.log10(target_power / residual_power))


def lsd(
    clean: npt.ArrayLike,
    estimate: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    *,
    epsilon: float = config.EPS,
) -> float:
    """Log-spectral distance in decibels, Eq. (7.4). Lower is better."""
    ref, est = _pair(clean, estimate)
    clean_spec = np.abs(stft(ref, n_fft, hop)) ** 2
    estimate_spec = np.abs(stft(est, n_fft, hop)) ** 2
    log_clean = 10.0 * np.log10(clean_spec + epsilon)
    log_estimate = 10.0 * np.log10(estimate_spec + epsilon)
    per_frame = np.sqrt(np.mean((log_clean - log_estimate) ** 2, axis=0))
    return float(np.mean(per_frame))
