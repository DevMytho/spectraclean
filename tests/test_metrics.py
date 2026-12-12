"""Metric sanity checks from AGENT.md section 7."""

from __future__ import annotations

import numpy as np
import pytest

from spectraclean.metrics import lsd, si_sdr_db, snr_db, snr_improvement_db


def test_exact_estimate_has_infinite_snr() -> None:
    x = np.random.default_rng(0).normal(size=256)
    assert snr_db(x, x) == float("inf")


def test_snr_is_positive_for_a_nearby_estimate() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=1024)
    estimate = x + 0.1 * rng.normal(size=1024)
    assert snr_db(x, estimate) > 0.0


def test_snr_improvement() -> None:
    rng = np.random.default_rng(2)
    clean = rng.normal(size=1024)
    noisy = clean + 0.5 * rng.normal(size=1024)
    assert snr_improvement_db(clean, noisy, clean) == float("inf")
    assert snr_improvement_db(clean, noisy, noisy) == pytest.approx(0.0)


def test_si_sdr_is_scale_invariant() -> None:
    rng = np.random.default_rng(3)
    clean = rng.normal(size=512)
    estimate = clean + 0.2 * rng.normal(size=512)
    base = si_sdr_db(clean, estimate)
    assert si_sdr_db(clean, 7.5 * estimate) == pytest.approx(base, abs=1e-9)


def test_si_sdr_is_infinite_for_a_scaled_copy() -> None:
    clean = np.random.default_rng(4).normal(size=256)
    assert si_sdr_db(clean, -3.0 * clean) == float("inf")


def test_lsd_is_zero_for_identical_signals() -> None:
    x = np.random.default_rng(5).normal(size=2048)
    assert lsd(x, x) == pytest.approx(0.0, abs=1e-9)
    assert lsd(x, x + 0.01 * np.random.default_rng(6).normal(size=2048)) > 0.0


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        snr_db(np.zeros(10), np.zeros(11))
