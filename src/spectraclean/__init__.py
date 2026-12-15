"""SpectraClean: Fourier-domain audio denoising, built from the maths up.

The public facade is :mod:`spectraclean.pipeline`; the low-level building
blocks (DFT, STFT, noise model, gain rules, metrics) are also exported here
for convenience.
"""

from __future__ import annotations

from spectraclean.filters import Bandpass, SpectralSubtraction, Wiener
from spectraclean.metrics import lsd, si_sdr_db, snr_db, snr_improvement_db
from spectraclean.noise import add_noise, estimate_noise_psd, estimate_noise_psd_min_stats
from spectraclean.pipeline import denoise, gain_mask
from spectraclean.stft import cola_denominator, istft, stft

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Bandpass",
    "SpectralSubtraction",
    "Wiener",
    "add_noise",
    "cola_denominator",
    "denoise",
    "estimate_noise_psd",
    "estimate_noise_psd_min_stats",
    "gain_mask",
    "istft",
    "lsd",
    "si_sdr_db",
    "snr_db",
    "snr_improvement_db",
    "stft",
]
