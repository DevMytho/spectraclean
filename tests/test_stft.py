"""STFT/iSTFT: shapes, perfect reconstruction and the COLA check."""

from __future__ import annotations

import numpy as np
import pytest

from spectraclean.stft import cola_denominator, get_window, hann, istft, stft


@pytest.mark.parametrize("n", [1000, 4096, 111])
@pytest.mark.parametrize("backend", ["scratch", "numpy"])
def test_perfect_reconstruction(n: int, backend: str) -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    spectrum = stft(x, 512, 128, backend=backend)
    assert spectrum.shape == (257, 1 + -(-(n + 512 - 512) // 128))
    restored = istft(spectrum, 512, 128, length=n, backend=backend)
    np.testing.assert_allclose(restored, x, atol=1e-10)


def test_reconstruction_uses_edges() -> None:
    """The first and last samples must reconstruct (prop. 3.1, edges included)."""
    x = np.sin(2 * np.pi * 0.05 * np.arange(700))
    restored = istft(stft(x, 256, 64), 256, 64, length=x.size)
    np.testing.assert_allclose(restored[[0, -1]], x[[0, -1]], atol=1e-10)


def test_short_signal_is_supported() -> None:
    x = np.array([0.5, -0.5, 0.25])
    restored = istft(stft(x, 64, 16), 64, 16, length=x.size)
    np.testing.assert_allclose(restored, x, atol=1e-10)


def test_hann_is_periodic() -> None:
    """Periodic Hann is symmetric about N/2: ``w[n] == w[N - n]``."""
    w = hann(8)
    assert w[0] == pytest.approx(0.0)
    for n in range(1, w.size):
        assert w[n] == pytest.approx(w[w.size - n])


def test_cola_denominator_is_constant() -> None:
    denominator = cola_denominator(512, 128)
    assert denominator.shape == (128,)
    np.testing.assert_allclose(denominator, 1.5, atol=1e-12)


def test_unknown_window_raises() -> None:
    with pytest.raises(ValueError, match="unknown window"):
        get_window("triangle", 16)


def test_invalid_transform_arguments_raise() -> None:
    x = np.zeros(64)
    with pytest.raises(ValueError):
        stft(x, 0, 16)
    with pytest.raises(ValueError):
        stft(x, 64, 128)
    with pytest.raises(ValueError):
        stft(x, 64, 16, backend="cuda")
    with pytest.raises(ValueError, match="bins"):
        istft(np.zeros((4, 2), dtype=complex), 64, 16)


def test_istft_pads_short_input() -> None:
    spectrum = np.zeros((129, 3), dtype=complex)
    spectrum[10, :] = 1.0
    out = istft(spectrum, 256, 64, length=2000)
    assert out.shape == (2000,)
