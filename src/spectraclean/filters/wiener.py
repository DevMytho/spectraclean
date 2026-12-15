"""Wiener filter with a decision-directed a priori SNR estimate.

References: ``docs/maths/sections/06_wiener_filter.tex``. The gain is
Eq. (6.2), the ML estimate is Eq. (6.4), the decision-directed recursion is
Eq. (6.8), and the applied gain is Eq. (6.9).
"""

from __future__ import annotations

import numpy as np

from spectraclean import config
from spectraclean.filters.base import STFTDenoiser
from spectraclean.stft import ComplexArray, RealArray


class Wiener(STFTDenoiser):
    """Gain ``G = xi / (1 + xi)`` with decision-directed smoothing, Eq. (6.9).

    The filter is stateful across frames: it is evaluated in time order, using
    the previous frame's denoised power. Output is in ``[0, 1)``.

    Args:
        n_fft: frame length in samples.
        hop: frame advance in samples.
        a: decision-directed smoothing factor in ``[0, 1)``; near 1 gives a
            smooth gain and less musical noise, at the cost of lag at onsets.
        xi_min: floor on the a priori SNR.
        window: analysis/synthesis window name.
        noise_estimation: ``"auto"`` (default), ``"profile"`` or
            ``"minimum"``; see :class:`~spectraclean.filters.base.STFTDenoiser`.
    """

    def __init__(
        self,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        a: float = config.A,
        xi_min: float = config.XI_MIN,
        window: str = config.WINDOW,
        noise_estimation: str = "auto",
    ) -> None:
        super().__init__(n_fft=n_fft, hop=hop, window=window, noise_estimation=noise_estimation)
        if not 0.0 <= a < 1.0:
            raise ValueError(f"a must lie in [0, 1), got {a}")
        if xi_min <= 0.0:
            raise ValueError(f"xi_min must be positive, got {xi_min}")
        self.a = float(a)
        self.xi_min = float(xi_min)

    def gain(self, spectrum: ComplexArray, noise_psd: RealArray, sample_rate: int) -> RealArray:
        """Return the decision-directed Wiener gain, Eq. (6.8)-(6.9)."""
        del sample_rate
        power = np.abs(spectrum) ** 2
        n_bins, n_frames = spectrum.shape

        a_posteriori = power / noise_psd[:, None]
        xi = np.maximum(a_posteriori[:, 0] - 1.0, 0.0)
        xi = np.maximum(xi, self.xi_min)

        mask = np.empty((n_bins, n_frames), dtype=np.float64)
        previous_power = np.zeros(n_bins, dtype=np.float64)
        for m in range(n_frames):
            ml = np.maximum(a_posteriori[:, m] - 1.0, 0.0)
            xi = self.a * previous_power / noise_psd + (1.0 - self.a) * ml
            xi = np.maximum(xi, self.xi_min)
            gain = xi / (1.0 + xi)
            mask[:, m] = gain
            previous_power = (gain * gain) * power[:, m]
        return mask
