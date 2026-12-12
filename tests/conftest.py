"""Shared synthetic fixtures: no audio files needed (AGENT.md section 7)."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="session")
def sample_rate() -> int:
    return 16000


@pytest.fixture(scope="session")
def tone_signal(sample_rate: int) -> np.ndarray:
    """Two tones with 0.5 s of leading silence (a noise-only region)."""
    t = np.arange(int(2.5 * sample_rate)) / sample_rate
    gate = (t >= 0.5).astype(np.float64)
    return gate * (0.30 * np.sin(2 * np.pi * 440.0 * t) + 0.20 * np.sin(2 * np.pi * 1200.0 * t))


@pytest.fixture(scope="session")
def noisy_tone(tone_signal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(noisy, clean, noise)`` at 5 dB SNR with fixed seed."""
    from spectraclean.noise import add_noise

    noisy, noise = add_noise(tone_signal, 5.0, kind="white", seed=1)
    return noisy, tone_signal, noise


@pytest.fixture(scope="session")
def noise_profile(noisy_tone: tuple[np.ndarray, np.ndarray, np.ndarray], sample_rate: int):
    """The leading 0.5 s noise-only stretch of the noisy signal."""
    noisy, _, _ = noisy_tone
    return noisy[: int(0.5 * sample_rate)]
