"""Frequency-domain band-pass / low-pass / high-pass baselines.

The gain is a hard mask: 1 inside the pass band, 0 outside. This is the
baseline of ``docs/maths/sections/01_fourier.tex`` (Remark on frequency-domain
filtering) and shows the ringing that motivates the statistical denoisers.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from spectraclean import config
from spectraclean.filters.base import STFTDenoiser
from spectraclean.stft import ComplexArray, RealArray


class Bandpass(STFTDenoiser):
    """Keep bins between ``low_hz`` and ``high_hz``, discard the rest.

    Args:
        low_hz: lower edge in hertz; ``0`` makes it a low-pass.
        high_hz: upper edge in hertz; use ``sample_rate / 2`` for a high-pass.
        n_fft: frame length in samples.
        hop: frame advance in samples.
        window: analysis/synthesis window name.
        noise_estimation: accepted for a uniform pipeline API; the band-pass
            gain does not use a noise estimate.
    """

    def __init__(
        self,
        low_hz: float = config.BANDPASS_LOW_HZ,
        high_hz: float = config.BANDPASS_HIGH_HZ,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        window: str = config.WINDOW,
        noise_estimation: str = "auto",
    ) -> None:
        super().__init__(n_fft=n_fft, hop=hop, window=window, noise_estimation=noise_estimation)
        if low_hz < 0 or high_hz < 0:
            raise ValueError("band edges must be non-negative")
        if low_hz >= high_hz:
            raise ValueError(f"low_hz must be below high_hz, got {low_hz} >= {high_hz}")
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)

    def gain(self, spectrum: ComplexArray, noise_psd: RealArray, sample_rate: int) -> RealArray:
        """Return ``1`` inside the pass band and ``0`` outside, for every frame."""
        frequencies = np.arange(spectrum.shape[0]) * sample_rate / self.n_fft
        keep = (frequencies >= self.low_hz) & (frequencies <= self.high_hz)
        mask = np.repeat(keep[:, None].astype(np.float64), spectrum.shape[1], axis=1)
        return mask


class Lowpass(Bandpass):
    """Convenience band-pass with ``low_hz = 0``."""

    def __init__(
        self,
        cutoff_hz: float = config.BANDPASS_HIGH_HZ,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        window: str = config.WINDOW,
    ) -> None:
        super().__init__(0.0, cutoff_hz, n_fft=n_fft, hop=hop, window=window)


class Highpass(Bandpass):
    """Convenience band-pass with ``high_hz = sample_rate / 2``.

    The upper edge is set at call time from the sample rate; a large default
    keeps the constructor simple.
    """

    def __init__(
        self,
        cutoff_hz: float = config.BANDPASS_LOW_HZ,
        n_fft: int = config.N_FFT,
        hop: int = config.HOP,
        window: str = config.WINDOW,
    ) -> None:
        super().__init__(cutoff_hz, 1.0e9, n_fft=n_fft, hop=hop, window=window)


def bandpass_mask(
    n_bins: int, n_frames: int, sample_rate: int, n_fft: int, low_hz: float, high_hz: float
) -> npt.NDArray[np.float64]:
    """Build a standalone band-pass mask, for plots and tests."""
    frequencies = np.arange(n_bins) * sample_rate / n_fft
    keep = (frequencies >= low_hz) & (frequencies <= high_hz)
    return np.repeat(keep[:, None].astype(np.float64), n_frames, axis=1)
