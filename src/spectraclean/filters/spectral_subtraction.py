"""Spectral subtraction with over-subtraction and a spectral floor.

References: ``docs/maths/sections/05_spectral_subtraction.tex``. The a
posteriori SNR is Eq. (5.2), the gain rule is Eq. (5.4), and the applied
spectrum is Eq. (5.5).
"""

from __future__ import annotations

import numpy as np

from spectraclean import config
from spectraclean.filters.base import STFTDenoiser
from spectraclean.stft import ComplexArray, RealArray


class SpectralSubtraction(STFTDenoiser):
    """Gain ``G = max(sqrt(max(1 - alpha / gamma, 0)), beta)``, Eq. (5.4).

    Args:
        n_fft: frame length in samples.
        hop: frame advance in samples.
        alpha: over-subtraction factor; larger removes more noise and more
            signal.
        beta: spectral floor in ``[0, 1)``; larger leaves more background
            noise but less musical noise.
        window: analysis/synthesis window name.
        noise_estimation: ``"auto"`` (default), ``"profile"`` or
            ``"minimum"``; see :class:`~spectraclean.filters.base.STFTDenoiser`.
    """

    def __init__(
        self,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        alpha: float = config.ALPHA,
        beta: float = config.BETA,
        window: str = config.WINDOW,
        noise_estimation: str = "auto",
    ) -> None:
        super().__init__(n_fft=n_fft, hop=hop, window=window, noise_estimation=noise_estimation)
        if alpha < 1.0:
            raise ValueError(f"alpha must be at least 1, got {alpha}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must lie in [0, 1), got {beta}")
        self.alpha = float(alpha)
        self.beta = float(beta)

    def gain(self, spectrum: ComplexArray, noise_psd: RealArray, sample_rate: int) -> RealArray:
        """Return the spectral-subtraction gain, Eq. (5.4)."""
        del sample_rate
        gamma = np.abs(spectrum) ** 2 / noise_psd[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.sqrt(np.maximum(1.0 - self.alpha / gamma, 0.0))
        gain = np.where(np.isfinite(gain), gain, self.beta)
        return np.asarray(np.maximum(gain, self.beta), dtype=np.float64)
