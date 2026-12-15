"""Discrete Fourier transforms, implemented from scratch in NumPy.

The definitions follow ``docs/maths/sections/02_sampling_dft.tex``:
the DFT is Eq. (2.2), its inverse Eq. (2.3), and the radix-2 Cooley-Tukey
butterfly is Eq. (2.6).

No ``numpy.fft`` call appears in this module: the point of the project is to
implement the transform. ``numpy.fft`` is used in the tests as an oracle.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt

ComplexArray = npt.NDArray[np.complex128]
RealArray = npt.NDArray[np.float64]


def _as_complex(x: npt.ArrayLike) -> ComplexArray:
    """Return ``x`` as a complex128 array, without copying when possible."""
    return np.asarray(x, dtype=np.complex128)


def naive_dft(x: npt.ArrayLike) -> ComplexArray:
    """Naive DFT, Eq. (2.2): ``X[k] = sum_n x[n] W_N^{kn}``.

    This is the direct O(N^2) evaluation, kept as the reference for the fast
    transform. The transform runs along the last axis.
    """
    arr = _as_complex(x)
    n = arr.shape[-1]
    k = np.arange(n)
    w = np.exp(-2j * np.pi * np.outer(k, k) / n)  # W_N^{kn}, row k, column n
    return np.asarray(w @ arr, dtype=np.complex128)


def naive_idft(X: npt.ArrayLike) -> ComplexArray:
    """Naive inverse DFT, Eq. (2.3): ``x[n] = (1/N) sum_k X[k] W_N^{-kn}``."""
    arr = _as_complex(X)
    n = arr.shape[-1]
    k = np.arange(n)
    w = np.exp(2j * np.pi * np.outer(k, k) / n)
    return np.asarray((w @ arr) / n, dtype=np.complex128)


def fft(x: npt.ArrayLike) -> ComplexArray:
    """Iterative radix-2 FFT along the last axis, Eq. (2.6).

    The input length must be a power of two. The algorithm first permutes the
    samples into bit-reversed order, then combines pairs of blocks with the
    butterfly ``(a + W b, a - W b)``, doubling the block size each pass.

    Raises:
        ValueError: if the last axis length is not a power of two (or is zero).
    """
    arr = _as_complex(x)
    if arr.ndim == 0:
        raise ValueError("fft expects an array, not a scalar")
    n = arr.shape[-1]
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"fft requires a power-of-two length, got {n}")
    if n == 1:
        return np.asarray(arr.copy(), dtype=np.complex128)

    levels = n.bit_length() - 1
    # Bit-reversal permutation: rev[i] = reverse of i in `levels` bits.
    rev: npt.NDArray[np.intp] = np.zeros(n, dtype=np.intp)
    index: npt.NDArray[np.intp] = np.arange(n, dtype=np.intp)
    for bit in range(levels):
        rev = np.asarray((rev << 1) | ((index >> bit) & 1), dtype=np.intp)
    arr = cast(ComplexArray, np.asarray(arr[..., rev], dtype=np.complex128))

    size = 2
    while size <= n:
        half = size // 2
        twiddle = np.exp(-2j * np.pi * np.arange(half) / size)
        for start in range(0, n, size):
            left = arr[..., start : start + half].copy()
            right = arr[..., start + half : start + size] * twiddle
            arr[..., start : start + half] = left + right
            arr[..., start + half : start + size] = left - right
        size *= 2
    return np.asarray(arr, dtype=np.complex128)


def ifft(X: npt.ArrayLike) -> ComplexArray:
    """Inverse FFT along the last axis, using ``ifft(X) = conj(fft(conj(X))) / N``."""
    arr = _as_complex(X)
    return np.asarray(np.conj(fft(np.conj(arr))) / arr.shape[-1], dtype=np.complex128)


def rfft(x: npt.ArrayLike, n: int | None = None) -> ComplexArray:
    """One-sided DFT of a real signal, along the last axis.

    Returns bins ``0 .. n // 2``, the independent half of the spectrum
    (conjugate symmetry, docs/maths section 2.3). For non-power-of-two lengths
    the naive DFT is used, so the helper stays exact for any length.
    """
    arr = np.asarray(x, dtype=np.float64)
    if n is not None and n != arr.shape[-1]:
        arr = _resize_last_axis(arr, n)
    length = arr.shape[-1]
    bins = length // 2 + 1
    if length & (length - 1) == 0:
        return fft(arr)[..., :bins]
    return naive_dft(arr)[..., :bins]


def irfft(X: npt.ArrayLike, n: int) -> RealArray:
    """Inverse of :func:`rfft`: rebuild the real signal of length ``n``.

    The missing (negative frequency) bins are filled from conjugate symmetry,
    then an inverse transform is applied and the real part is returned.
    """
    arr = _as_complex(X)
    bins = arr.shape[-1]
    if n < 2 * (bins - 1) or n > 2 * (bins - 1) + 1:
        raise ValueError(f"irfft: {bins} bins are inconsistent with length {n}")
    full = np.zeros(arr.shape[:-1] + (n,), dtype=np.complex128)
    full[..., :bins] = arr
    if n % 2 == 0:
        full[..., bins:] = np.conj(arr[..., 1:-1][..., ::-1])
    else:
        full[..., bins:] = np.conj(arr[..., 1:][..., ::-1])
    inverse = ifft(full) if n & (n - 1) == 0 else naive_idft(full)
    return np.asarray(inverse.real, dtype=np.float64)


def _resize_last_axis(arr: RealArray, n: int) -> RealArray:
    """Zero-pad or truncate the last axis of ``arr`` to length ``n``."""
    length = arr.shape[-1]
    if length == n:
        return arr
    out = np.zeros(arr.shape[:-1] + (n,), dtype=np.float64)
    keep = min(length, n)
    out[..., :keep] = arr[..., :keep]
    return out
