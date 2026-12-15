"""Shared analysis -> gain -> synthesis template for all denoisers.

A denoiser only supplies the gain rule ``G[k, m]``; this base class handles
the STFT, the noise PSD estimate, the multiplication and the inverse transform
(ARCHITECTURE.md section 3, decision D4).
"""

from __future__ import annotations

from typing import Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt

from spectraclean import config
from spectraclean.noise import estimate_noise_psd, estimate_noise_psd_min_stats
from spectraclean.stft import ComplexArray, RealArray, istft, stft

NoiseEstimation = Literal["auto", "profile", "minimum"]

#: Allowed values of the ``noise_estimation`` argument.
NOISE_ESTIMATION_MODES = ("auto", "profile", "minimum")


@runtime_checkable
class Denoiser(Protocol):
    """Contract for a denoiser (ARCHITECTURE.md section 4)."""

    def __call__(
        self,
        noisy: npt.ArrayLike,
        sample_rate: int,
        *,
        noise_profile: npt.ArrayLike | None = None,
    ) -> RealArray: ...


class STFTDenoiser:
    """Base class: analysis, gain, synthesis with the noisy phase kept.

    Subclasses implement :meth:`gain`. The gain array has the same shape as
    the noisy STFT, is real, and lies in ``[0, 1]``.

    Args:
        n_fft: frame length in samples.
        hop: frame advance in samples.
        window: analysis/synthesis window name.
        noise_profile_seconds: fallback profile length when the ``"profile"``
            estimator is used without a noise-only segment. The recording is
            then assumed to start with noise only (assumption A3).
        noise_estimation: how ``lambda_d[k]`` is obtained (Eqs. 4.6-4.10):

            * ``"auto"`` -- use a given profile, else minimum statistics;
            * ``"profile"`` -- average the power over noise-only samples;
            * ``"minimum"`` -- minimum statistics; no noise-only region needed.
    """

    def __init__(
        self,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        window: str = config.WINDOW,
        noise_profile_seconds: float = config.NOISE_PROFILE_SECONDS,
        noise_estimation: str = "auto",
    ) -> None:
        if noise_profile_seconds <= 0:
            raise ValueError("noise_profile_seconds must be positive")
        if noise_estimation not in NOISE_ESTIMATION_MODES:
            raise ValueError(
                f"noise_estimation must be one of {NOISE_ESTIMATION_MODES}, "
                f"got {noise_estimation!r}"
            )
        self.n_fft = n_fft
        self.hop = hop
        self.window = window
        self.noise_profile_seconds = noise_profile_seconds
        self.noise_estimation = cast(NoiseEstimation, noise_estimation)

    def gain(self, spectrum: ComplexArray, noise_psd: RealArray, sample_rate: int) -> RealArray:
        """Return the real gain ``G[k, m]``; implemented by subclasses."""
        raise NotImplementedError

    def noise_psd(
        self, noisy: RealArray, noise_profile: npt.ArrayLike | None, sample_rate: int
    ) -> RealArray:
        """Estimate ``lambda_d[k]``, with a fail-safe floor.

        ``"auto"`` uses ``noise_profile`` when one is given and minimum
        statistics otherwise (Eqs. 4.7-4.10), so the common case needs no
        noise-only lead-in.
        """
        mode: str = self.noise_estimation
        if mode == "auto":
            mode = "profile" if noise_profile is not None else "minimum"

        if mode == "minimum":
            psd = estimate_noise_psd_min_stats(
                noisy, self.n_fft, self.hop, self.window, sample_rate=sample_rate
            )
        else:
            if noise_profile is None:
                n_profile = int(round(self.noise_profile_seconds * sample_rate))
                profile = noisy[:n_profile]
            else:
                profile = np.asarray(noise_profile, dtype=np.float64).ravel()
            psd = estimate_noise_psd(profile, self.n_fft, self.hop, self.window)
        return np.maximum(psd, config.EPS)

    def _mask(
        self,
        spectrum: ComplexArray,
        signal: RealArray,
        sample_rate: int,
        noise_profile: npt.ArrayLike | None,
    ) -> RealArray:
        """Estimate the noise, apply the subclass gain rule and clip to [0, 1]."""
        psd = self.noise_psd(signal, noise_profile, sample_rate)
        mask = np.asarray(self.gain(spectrum, psd, sample_rate), dtype=np.float64)
        if mask.shape != spectrum.shape:
            raise ValueError(f"gain shape {mask.shape} does not match STFT {spectrum.shape}")
        return np.clip(mask, 0.0, 1.0)

    def compute_gain(
        self,
        noisy: npt.ArrayLike,
        sample_rate: int,
        *,
        noise_profile: npt.ArrayLike | None = None,
    ) -> RealArray:
        """Return the gain mask without synthesising audio (used by the demo)."""
        signal = np.asarray(noisy, dtype=np.float64).ravel()
        _check_signal(signal, sample_rate)
        spectrum = stft(signal, self.n_fft, self.hop, self.window)
        return self._mask(spectrum, signal, sample_rate, noise_profile)

    def __call__(
        self,
        noisy: npt.ArrayLike,
        sample_rate: int,
        *,
        noise_profile: npt.ArrayLike | None = None,
    ) -> RealArray:
        """Denoise ``noisy``; the result has the same length as the input."""
        signal = np.asarray(noisy, dtype=np.float64).ravel()
        _check_signal(signal, sample_rate)
        spectrum = stft(signal, self.n_fft, self.hop, self.window)
        mask = self._mask(spectrum, signal, sample_rate, noise_profile)
        return istft(mask * spectrum, self.n_fft, self.hop, self.window, length=signal.size)


def _check_signal(signal: RealArray, sample_rate: int) -> None:
    """Validate a time-domain input before processing."""
    if signal.size == 0:
        raise ValueError("input signal is empty")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
