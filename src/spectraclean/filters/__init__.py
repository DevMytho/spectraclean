"""Gain rules: band-pass baseline, spectral subtraction and the Wiener filter."""

from __future__ import annotations

from spectraclean.filters.base import Denoiser, STFTDenoiser
from spectraclean.filters.freq_filters import Bandpass, Highpass, Lowpass, bandpass_mask
from spectraclean.filters.spectral_subtraction import SpectralSubtraction
from spectraclean.filters.wiener import Wiener

__all__ = [
    "Bandpass",
    "Denoiser",
    "Highpass",
    "Lowpass",
    "STFTDenoiser",
    "SpectralSubtraction",
    "Wiener",
    "bandpass_mask",
]
