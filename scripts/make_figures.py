"""Regenerate the README figures.

Writes ``docs/assets/gain_mask.png``: the noisy spectrogram, the denoised
spectrogram and the Wiener gain mask, for one reproducible example.

Usage::

    python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectraclean import config  # noqa: E402
from spectraclean.noise import add_noise  # noqa: E402
from spectraclean.pipeline import denoise, gain_mask  # noqa: E402
from spectraclean.stft import stft  # noqa: E402

SAMPLE_RATE = config.SAMPLE_RATE


def synthetic_speech(seconds: float = 2.5) -> np.ndarray:
    """Two tones gated into syllables, with 0.5 s of leading silence."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    gate = ((t >= 0.5) & ((t % 0.9) > 0.25)).astype(np.float64)
    return gate * (0.30 * np.sin(2 * np.pi * 440.0 * t) + 0.20 * np.sin(2 * np.pi * 1600.0 * t))


def main() -> int:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required: pip install -e '.[app]'", file=sys.stderr)
        return 1

    clean = synthetic_speech()
    noisy, _ = add_noise(clean, 5.0, kind="white", seed=0)
    profile = noisy[: int(0.5 * SAMPLE_RATE)]
    denoised = denoise(noisy, SAMPLE_RATE, "wiener", noise_profile=profile)
    mask = gain_mask(noisy, SAMPLE_RATE, "wiener", noise_profile=profile)

    def magnitude(signal: np.ndarray) -> np.ndarray:
        return 20.0 * np.log10(np.abs(stft(signal)) + config.EPS)

    noisy_db = magnitude(noisy)
    denoised_db = magnitude(denoised)
    lower = float(np.percentile(denoised_db, 5))
    upper = float(np.percentile(noisy_db, 99.5))
    extent = (0.0, clean.size / SAMPLE_RATE, 0.0, SAMPLE_RATE / 2.0)

    figure, axes = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    image = axes[0].imshow(
        noisy_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=lower,
        vmax=upper,
    )
    axes[0].set_title("Noisy input")
    axes[1].imshow(
        denoised_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=lower,
        vmax=upper,
    )
    axes[1].set_title("Denoised (Wiener)")
    axes[2].imshow(
        np.clip(mask, 0.0, 1.0),
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="gray",
        vmin=0.0,
        vmax=1.0,
    )
    axes[2].set_title("Gain mask G[k, m]")
    for axis in axes:
        axis.set_xlabel("time (s)")
        axis.set_ylabel("frequency (Hz)")
    figure.colorbar(image, ax=axes[:2], label="dB", shrink=0.8)
    figure.colorbar(axes[2].images[0], ax=axes[2], label="gain", shrink=0.8)

    output = ROOT / "docs" / "assets" / "gain_mask.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130)
    plt.close(figure)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
