"""High-level facade: choose a denoiser by name and run it.

The CLI and the Streamlit app call only this module plus :mod:`io` and
:mod:`metrics` (ARCHITECTURE.md section 3).
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy.typing as npt

from spectraclean.filters import Bandpass, SpectralSubtraction, STFTDenoiser, Wiener
from spectraclean.stft import RealArray

#: Method name -> denoiser class. New denoisers register here only (D6).
REGISTRY: dict[str, type[STFTDenoiser]] = {
    "bandpass": Bandpass,
    "specsub": SpectralSubtraction,
    "wiener": Wiener,
}


def make_denoiser(method: str, **params: Any) -> STFTDenoiser:
    """Instantiate the denoiser named ``method``, forwarding known parameters.

    Unknown parameters are ignored so the CLI can pass every tuning flag to
    every method.

    Raises:
        ValueError: for an unknown method name.
    """
    try:
        cls = REGISTRY[method]
    except KeyError as exc:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(REGISTRY)}") from exc
    accepted = set(inspect.signature(cls).parameters)
    return cls(**{key: value for key, value in params.items() if key in accepted})


def denoise(
    noisy: npt.ArrayLike,
    sample_rate: int,
    method: str = "wiener",
    *,
    noise_profile: npt.ArrayLike | None = None,
    **params: Any,
) -> RealArray:
    """Denoise ``noisy`` with the named method.

    Args:
        noisy: time-domain input, float64 in ``[-1, 1]``.
        sample_rate: sampling rate in hertz.
        method: key of :data:`REGISTRY`.
        noise_profile: noise-only samples used to estimate ``lambda_d[k]``.
            When omitted, the first 0.5 s of ``noisy`` is used.
        **params: method parameters (``n_fft``, ``hop``, ``alpha``, ...).

    Returns:
        Denoised signal with the same length as ``noisy``.
    """
    return make_denoiser(method, **params)(noisy, sample_rate, noise_profile=noise_profile)


def gain_mask(
    noisy: npt.ArrayLike,
    sample_rate: int,
    method: str = "wiener",
    *,
    noise_profile: npt.ArrayLike | None = None,
    **params: Any,
) -> RealArray:
    """Return the gain mask ``G[k, m]`` the method applied (for plots)."""
    denoiser = make_denoiser(method, **params)
    return denoiser.compute_gain(noisy, sample_rate, noise_profile=noise_profile)
