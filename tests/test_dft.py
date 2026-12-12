"""DFT/FFT checks against numpy.fft, the test-only oracle (AGENT.md section 7)."""

from __future__ import annotations

import numpy as np
import pytest

from spectraclean.dft import fft, ifft, irfft, naive_dft, naive_idft, rfft


@pytest.mark.parametrize("n", [8, 64, 1024])
def test_fft_matches_numpy(n: int) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-9)


@pytest.mark.parametrize("n", [8, 64, 256])
def test_naive_dft_matches_numpy(n: int) -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    np.testing.assert_allclose(naive_dft(x), np.fft.fft(x), atol=1e-9)


def test_inverse_round_trip() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=256)
    np.testing.assert_allclose(ifft(fft(x)), x, atol=1e-10)
    np.testing.assert_allclose(naive_idft(naive_dft(x)), x, atol=1e-9)


def test_parseval() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=128)
    left = np.sum(x * x)
    right = np.sum(np.abs(fft(x)) ** 2) / x.size
    np.testing.assert_allclose(left, right, rtol=1e-12)


def test_linearity_and_shift() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=64)
    h = rng.normal(size=64)
    np.testing.assert_allclose(fft(2 * x - 3 * h), 2 * fft(x) - 3 * fft(h), atol=1e-10)

    shifted = np.roll(x, 5)
    expected = np.fft.fft(shifted)
    np.testing.assert_allclose(fft(shifted), expected, atol=1e-9)


def test_conjugate_symmetry_for_real_input() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=64)
    spectrum = fft(x)
    np.testing.assert_allclose(spectrum[1:], np.conj(spectrum[1:][::-1]), atol=1e-12)


def test_non_power_of_two_raises() -> None:
    with pytest.raises(ValueError, match="power-of-two"):
        fft(np.zeros(12))


def test_batched_fft_along_last_axis() -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(size=(3, 32))
    np.testing.assert_allclose(fft(x), np.fft.fft(x, axis=-1), atol=1e-9)


@pytest.mark.parametrize("n", [8, 16, 9, 33])
def test_rfft_irfft_round_trip(n: int) -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=n)
    bins = rfft(x)
    assert bins.shape == (n // 2 + 1,)
    np.testing.assert_allclose(irfft(bins, n), x, atol=1e-10)


def test_irfft_rejects_bad_length() -> None:
    with pytest.raises(ValueError):
        irfft(np.zeros(4, dtype=complex), 20)
