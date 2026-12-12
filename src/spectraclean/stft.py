"""Windows, STFT and inverse STFT by weighted overlap-add.

References: ``docs/maths/sections/03_windowing_stft.tex``, Eq. (3.1) for the
analysis transform, Eq. (3.2) for the periodic Hann window, and Eq. (3.4) for
the weighted-overlap-add synthesis (WOLA). Perfect reconstruction is
Proposition 3.1.

The transform is computed with the project's own FFT (``dft.py``). A
``backend="numpy"`` switch is available for speed, as allowed by AGENT.md
rule 2; the default is the from-scratch path.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from spectraclean import config
from spectraclean.dft import irfft, rfft

RealArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]

WindowName = str


def hann(n: int) -> RealArray:
    """Periodic Hann window, Eq. (3.2): ``w[n] = (1 - cos(2 pi n / N)) / 2``."""
    if n <= 0:
        raise ValueError(f"window length must be positive, got {n}")
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))


def rectangular(n: int) -> RealArray:
    """Rectangular window; useful as a baseline and in teaching plots."""
    if n <= 0:
        raise ValueError(f"window length must be positive, got {n}")
    return np.ones(n, dtype=np.float64)


_WINDOWS = {"hann": hann, "rect": rectangular, "rectangular": rectangular}


def get_window(name: WindowName, n: int) -> RealArray:
    """Return the window called ``name`` of length ``n``.

    Raises:
        ValueError: for an unknown window name.
    """
    try:
        factory = _WINDOWS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown window {name!r}; choose from {sorted(_WINDOWS)}") from exc
    return factory(n)


def _validate(n_fft: int, hop: int) -> None:
    if n_fft < 2:
        raise ValueError(f"n_fft must be at least 2, got {n_fft}")
    if not 0 < hop <= n_fft:
        raise ValueError(f"hop must satisfy 0 < hop <= n_fft, got hop={hop}, n_fft={n_fft}")


def frame_count(n_samples: int, n_fft: int, hop: int) -> int:
    """Number of frames needed to cover ``n_samples`` with the given hop.

    Padding of ``n_fft // 2`` on both sides is added first, so frame ``m`` is
    centred at sample ``m * hop`` (docs/maths section 3.1).
    """
    _validate(n_fft, hop)
    pad = n_fft // 2
    padded = max(n_samples + 2 * pad, n_fft)
    return 1 + -(-(padded - n_fft) // hop)  # ceiling division


def stft(
    x: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: WindowName = config.WINDOW,
    *,
    backend: str = "scratch",
) -> ComplexArray:
    """Short-time Fourier transform, Eq. (3.1).

    Args:
        x: real signal, shape ``(n_samples,)``.
        n_fft: frame length in samples.
        hop: frame advance in samples.
        window: window name (``"hann"`` by default).
        backend: ``"scratch"`` uses the project FFT; ``"numpy"`` uses
            ``numpy.fft.rfft`` for speed.

    Returns:
        One-sided complex spectrum, shape ``(n_fft // 2 + 1, n_frames)``,
        frame ``m`` centred at sample ``m * hop``.
    """
    signal = np.asarray(x, dtype=np.float64).ravel()
    _validate(n_fft, hop)
    if backend not in {"scratch", "numpy"}:
        raise ValueError(f"backend must be 'scratch' or 'numpy', got {backend!r}")

    pad = n_fft // 2
    if signal.size >= 2 and pad <= signal.size - 1:
        padded = np.pad(signal, pad, mode="reflect")
    else:
        padded = np.pad(signal, pad, mode="constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")

    n_frames = 1 + max(0, -(-(padded.size - n_fft) // hop))
    needed = (n_frames - 1) * hop + n_fft
    if needed > padded.size:
        padded = np.pad(padded, (0, needed - padded.size), mode="constant")
    starts = np.arange(n_frames) * hop
    frames = padded[starts[:, None] + np.arange(n_fft)[None, :]]  # (frames, n_fft)
    frames = frames * get_window(window, n_fft)[None, :]

    if backend == "numpy":
        spectra = np.fft.rfft(frames, n=n_fft, axis=-1)
    else:
        spectra = rfft(frames, n=n_fft)
    return np.ascontiguousarray(spectra.T)


def _synthesis_denominator(n_frames: int, n_fft: int, hop: int, window: RealArray) -> RealArray:
    """``sum_m w^2[n - mH]``, the denominator of Eq. (3.4)."""
    length = (n_frames - 1) * hop + n_fft
    denominator = np.zeros(length, dtype=np.float64)
    w_sq = window * window
    for m in range(n_frames):
        start = m * hop
        denominator[start : start + n_fft] += w_sq
    return denominator


def istft(
    X: npt.ArrayLike,
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: WindowName = config.WINDOW,
    *,
    length: int | None = None,
    backend: str = "scratch",
) -> RealArray:
    """Inverse STFT by weighted overlap-add, Eq. (3.4).

    Args:
        X: one-sided spectrum, shape ``(n_fft // 2 + 1, n_frames)``.
        length: trimmed output length in samples; defaults to the full interior.
        backend: ``"scratch"`` (project FFT) or ``"numpy"``.

    Returns:
        Real signal of length ``length`` (or the natural length when omitted).
    """
    spectrum = np.asarray(X, dtype=np.complex128)
    _validate(n_fft, hop)
    if spectrum.ndim != 2:
        raise ValueError(f"X must be 2-D (bins, frames), got shape {spectrum.shape}")
    if backend not in {"scratch", "numpy"}:
        raise ValueError(f"backend must be 'scratch' or 'numpy', got {backend!r}")

    n_bins, n_frames = spectrum.shape
    if n_bins != n_fft // 2 + 1:
        raise ValueError(f"X has {n_bins} bins, but n_fft={n_fft} needs {n_fft // 2 + 1}")
    if n_frames < 1:
        raise ValueError("X must contain at least one frame")

    if backend == "numpy":
        frames = np.fft.irfft(spectrum.T, n=n_fft, axis=-1)
    else:
        frames = irfft(spectrum.T, n_fft)
    w = get_window(window, n_fft)

    padded_length = (n_frames - 1) * hop + n_fft
    accumulator = np.zeros(padded_length, dtype=np.float64)
    for m in range(n_frames):
        start = m * hop
        accumulator[start : start + n_fft] += w * frames[m]
    denominator = _synthesis_denominator(n_frames, n_fft, hop, w)
    output = np.zeros_like(accumulator)
    np.divide(accumulator, denominator, out=output, where=denominator > 1e-12)

    pad = n_fft // 2
    interior = output[pad : padded_length - pad] if padded_length > 2 * pad else output
    if length is None:
        return interior
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if interior.size < length:
        return np.pad(interior, (0, length - interior.size), mode="constant")
    return interior[:length]


def cola_denominator(
    n_fft: int = config.N_FFT,
    hop: int = config.HOP,
    window: WindowName = config.WINDOW,
) -> RealArray:
    """Steady-state WOLA denominator over one hop, for the COLA check.

    With periodic Hann at ``hop = n_fft / 4`` the value is the constant 3/2
    derived in the remark after Proposition 3.1. A caller can test that all
    entries equal that constant, which is the property the maths report uses.
    """
    _validate(n_fft, hop)
    w = get_window(window, n_fft)
    total_length = n_fft + 4 * hop
    denominator = np.zeros(total_length, dtype=np.float64)
    for start in range(0, total_length - n_fft + 1, hop):
        denominator[start : start + n_fft] += w * w
    return denominator[n_fft : n_fft + hop]
