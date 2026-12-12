"""Benchmark the denoisers and regenerate ``results/``.

Protocol (DESIGN.md section 6):

* clean signals: synthetic sums of sinusoids and chirps, plus 0.5 s of leading
  silence so that a noise-only profile exists;
* noise: white and pink, reproducible from fixed seeds;
* input SNR grid: -5, 0, 5, 10, 15 dB, several utterances per cell;
* baselines: the unprocessed noisy input and the band-pass filter;
* metrics: SNR improvement and SI-SDR, reported as mean and standard deviation.

Datasets are never downloaded or committed; the script needs only NumPy.

Usage::

    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --quick
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectraclean import config  # noqa: E402
from spectraclean.metrics import si_sdr_db, snr_db, snr_improvement_db  # noqa: E402
from spectraclean.noise import add_noise  # noqa: E402
from spectraclean.pipeline import denoise  # noqa: E402

SAMPLE_RATE = config.SAMPLE_RATE
METHODS = ("bandpass", "specsub", "wiener")
METHOD_LABELS = {
    "bandpass": "Band-pass",
    "specsub": "Spectral subtraction",
    "wiener": "Wiener",
}
LEAD_SECONDS = 0.5


def make_clean(kind: int, seconds: float, seed: int) -> np.ndarray:
    """Build one synthetic clean signal with a silent lead-in.

    Four signal families exercise different spectra: two steady tones, a
    frequency sweep, a harmonic stack, and an amplitude-modulated tone.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    gate = (t >= LEAD_SECONDS).astype(np.float64)

    if kind % 4 == 0:
        frequencies = rng.uniform(200.0, 2500.0, size=2)
        signal = sum(
            0.25 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) for f in frequencies
        )
    elif kind % 4 == 1:
        start, stop = rng.uniform(150.0, 800.0), rng.uniform(1500.0, 3500.0)
        sweep = np.linspace(start, stop, t.size)
        phase = 2 * np.pi * np.cumsum(sweep) / SAMPLE_RATE
        signal = 0.35 * np.sin(phase)
    elif kind % 4 == 2:
        fundamental = rng.uniform(120.0, 300.0)
        signal = sum(
            0.9**h * 0.15 * np.sin(2 * np.pi * fundamental * (h + 1) * t) for h in range(4)
        )
    else:
        carrier = rng.uniform(400.0, 2000.0)
        modulator = rng.uniform(2.0, 8.0)
        signal = (
            0.3 * (1.0 + 0.5 * np.sin(2 * np.pi * modulator * t)) * np.sin(2 * np.pi * carrier * t)
        )
    return gate * signal


def evaluate_cell(
    clean: np.ndarray, snr_db_in: float, noise_kind: str, seed: int
) -> list[dict[str, object]]:
    """Run every method on one (signal, SNR, noise) cell."""
    noisy, noise = add_noise(clean, snr_db_in, kind=noise_kind, seed=seed)
    profile = noise[: int(LEAD_SECONDS * SAMPLE_RATE)]

    rows: list[dict[str, object]] = [
        {
            "method": "noisy input",
            "input_snr_db": snr_db(clean, noisy),
            "snr_improvement_db": 0.0,
            "si_sdr_db": si_sdr_db(clean, noisy),
        }
    ]
    for method in METHODS:
        estimate = denoise(noisy, SAMPLE_RATE, method, noise_profile=profile)
        rows.append(
            {
                "method": METHOD_LABELS[method],
                "input_snr_db": snr_db(clean, noisy),
                "snr_improvement_db": snr_improvement_db(clean, noisy, estimate),
                "si_sdr_db": si_sdr_db(clean, estimate),
            }
        )
    return rows


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Mean and standard deviation per (noise kind, input SNR, method)."""
    groups: dict[tuple[str, float, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["noise_kind"]), float(row["input_snr_db_target"]), str(row["method"]))
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, object]] = []
    for (noise_kind, snr_target, method), members in sorted(groups.items()):
        improvements = np.array([float(m["snr_improvement_db"]) for m in members])
        sisdr = np.array([float(m["si_sdr_db"]) for m in members])
        summary.append(
            {
                "noise_kind": noise_kind,
                "input_snr_db": snr_target,
                "method": method,
                "snr_improvement_db_mean": float(improvements.mean()),
                "snr_improvement_db_std": float(improvements.std()),
                "si_sdr_db_mean": float(sisdr.mean()),
                "si_sdr_db_std": float(sisdr.std()),
                "utterances": len(members),
            }
        )
    return summary


def write_outputs(summary: list[dict[str, object]], results_dir: Path) -> None:
    """Write ``results.csv`` and ``summary.md``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    columns = list(summary[0].keys())
    with (results_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in summary:
            writer.writerow({key: row[key] for key in columns})

    lines = [
        "# Benchmark results",
        "",
        "Synthetic clean signals (0.5 s of leading silence), fixed seeds,",
        "noise profile taken from the silent lead-in.",
        "",
        "| Noise | Input SNR (dB) | Method | ΔSNR (dB) | SI-SDR (dB) |",
        "|---|---|---|---|---|",
    ]
    for row in summary:
        lines.append(
            "| {noise_kind} | {input_snr_db:+.0f} | {method} | "
            "{snr_improvement_db_mean:+.2f} ± {snr_improvement_db_std:.2f} | "
            "{si_sdr_db_mean:.2f} ± {si_sdr_db_std:.2f} |".format(**row)
        )
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one utterance per cell")
    parser.add_argument("--utterances", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    utterances = 1 if args.quick else args.utterances
    snr_grid = [-5.0, 0.0, 5.0, 10.0, 15.0]
    noise_kinds = ("white", "pink")

    rows: list[dict[str, object]] = []
    for noise_kind in noise_kinds:
        for snr_target in snr_grid:
            for utterance in range(utterances):
                seed = 1000 * utterance + int((snr_target + 10.0) * 10) + 7
                clean = make_clean(utterance, args.seconds, seed=utterance + 1)
                for row in evaluate_cell(clean, snr_target, noise_kind, seed):
                    row["noise_kind"] = noise_kind
                    row["input_snr_db_target"] = snr_target
                    row["utterance"] = utterance
                    rows.append(row)
            print(f"done: {noise_kind} noise at {snr_target:+.0f} dB")

    write_outputs(summarize(rows), Path(args.out))
    print(f"\nwrote {Path(args.out) / 'results.csv'} and {Path(args.out) / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
