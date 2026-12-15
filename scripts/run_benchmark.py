"""Benchmark the denoisers and regenerate ``results/``.

Protocol (DESIGN.md section 6):

* clean signals: recorded speech from ``data/`` when any is present, else
  synthetic syllable-like bursts (fixed seeds);
* noise: white and pink, reproducible from fixed seeds;
* input SNR grid: -5, 0, 5, 10, 15 dB;
* two noise-estimation protocols:
  - ``oracle profile``: a noise-only lead-in gives the exact noise PSD;
  - ``hands-off``: the lead-in is removed and minimum statistics must find
    the noise in the pauses with no side information;
* baselines: the unprocessed noisy input and the band-pass filter;
* metrics: SNR improvement and SI-SDR, reported as mean and standard deviation.

Datasets are never downloaded or committed. The script needs only NumPy for
the synthetic path.

Usage::

    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --quick
    python scripts/run_benchmark.py --data data
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectraclean import config  # noqa: E402
from spectraclean.io import load_audio  # noqa: E402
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
AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3", ".m4a")


def _syllable_gate(t: npt.NDArray[np.float64], period: float, on: float) -> np.ndarray:
    """On/off gate with gaps, like speech syllables."""
    return ((t % period) > (period - on)).astype(np.float64)


def make_clean(kind: int, seconds: float, seed: int) -> np.ndarray:
    """Build one synthetic clean signal with a silent lead-in.

    Four signal families exercise different spectra: two steady tones, a
    frequency sweep, a harmonic stack, and an amplitude-modulated tone. Each
    is gated into syllables so that pauses exist, as in speech.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    lead = t < LEAD_SECONDS
    gate = _syllable_gate(t, period=0.9, on=0.6)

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
    return np.asarray(np.where(lead, 0.0, gate * signal), dtype=np.float64)


def load_real_signals(data_dir: Path, seconds: float, limit: int) -> list[np.ndarray]:
    """Read short clean clips from ``data_dir`` if any are present.

    Files shorter than half the target length are skipped. Each clip is cut to
    ``seconds``, resampled to 16 kHz and scaled to a peak of 0.4.
    """
    if not data_dir.is_dir():
        return []
    paths = sorted(path for path in data_dir.rglob("*") if path.suffix.lower() in AUDIO_SUFFIXES)
    signals: list[np.ndarray] = []
    wanted = int(seconds * SAMPLE_RATE)
    for path in paths:
        try:
            audio = load_audio(path, sr=SAMPLE_RATE)
        except (OSError, ValueError) as exc:
            print(f"skipping {path}: {exc}", file=sys.stderr)
            continue
        if audio.samples.size < wanted // 2:
            continue
        clip = audio.samples[:wanted]
        if clip.size < wanted:
            clip = np.pad(clip, (0, wanted - clip.size))
        peak = float(np.max(np.abs(clip)))
        if peak <= 0.0:
            continue
        signals.append(clip * (0.4 / peak))
        if len(signals) >= limit:
            break
    return signals


def evaluate_cell(
    clean: np.ndarray,
    snr_db_in: float,
    noise_kind: str,
    seed: int,
    *,
    noise_estimation: str,
    profile: np.ndarray | None,
) -> list[dict[str, object]]:
    """Run every method on one (signal, SNR, noise) cell."""
    noisy, _ = add_noise(clean, snr_db_in, kind=noise_kind, seed=seed)

    rows: list[dict[str, object]] = [
        {
            "method": "noisy input",
            "input_snr_db": snr_db(clean, noisy),
            "snr_improvement_db": 0.0,
            "si_sdr_db": si_sdr_db(clean, noisy),
        }
    ]
    for method in METHODS:
        estimate = denoise(
            noisy,
            SAMPLE_RATE,
            method,
            noise_profile=profile,
            noise_estimation=noise_estimation,
        )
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
    """Mean and standard deviation per (condition, noise, SNR, method)."""
    groups: dict[tuple[str, str, float, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            str(row["condition"]),
            str(row["noise_kind"]),
            float(row["input_snr_db_target"]),
            str(row["method"]),
        )
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, object]] = []
    for (condition, noise_kind, snr_target, method), members in sorted(groups.items()):
        improvements = np.array([float(m["snr_improvement_db"]) for m in members])
        sisdr = np.array([float(m["si_sdr_db"]) for m in members])
        summary.append(
            {
                "condition": condition,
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


def _table(summary: list[dict[str, object]], condition: str) -> list[str]:
    """Markdown table for one condition, averaged over noise types."""
    lines = [
        "| Input SNR (dB) | Method | ΔSNR (dB) | SI-SDR (dB) |",
        "|---|---|---|---|",
    ]
    grouped: dict[tuple[float, str], list[dict[str, object]]] = {}
    for row in summary:
        if row["condition"] != condition:
            continue
        key = (float(row["input_snr_db"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)

    for (snr_target, method), members in sorted(grouped.items()):
        improvement = float(np.mean([float(m["snr_improvement_db_mean"]) for m in members]))
        sisdr = float(np.mean([float(m["si_sdr_db_mean"]) for m in members]))
        lines.append(f"| {snr_target:+.0f} | {method} | {improvement:+.2f} | {sisdr:.2f} |")
    return lines


def write_outputs(
    summary: list[dict[str, object]], results_dir: Path, source: str, signals: int
) -> None:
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
        f"Clean signals: {source}, {signals} utterances per cell, fixed seeds.",
        "Noise: white and pink, means over both. Full per-noise breakdown:",
        "`results/results.csv`.",
        "",
        "## Hands-off (minimum statistics, no noise-only lead-in)",
        "",
        *_table(summary, "hands-off"),
        "",
        "## Oracle profile (noise-only lead-in, true noise PSD)",
        "",
        *_table(summary, "oracle"),
    ]
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="one utterance per cell")
    parser.add_argument("--utterances", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--data", default="data", help="directory to look for clean speech")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    utterances = 1 if args.quick else args.utterances
    real = load_real_signals(Path(args.data), args.seconds, limit=utterances)
    if real:
        signals = real
        source = f"recorded speech from {args.data}/ ({len(signals)} clips)"
    else:
        signals = [make_clean(index, args.seconds, seed=index + 1) for index in range(utterances)]
        source = "synthetic syllable-like bursts"
    print(f"clean signals: {source}")

    snr_grid = [-5.0, 0.0, 5.0, 10.0, 15.0]
    noise_kinds = ("white", "pink")
    lead = int(LEAD_SECONDS * SAMPLE_RATE)

    rows: list[dict[str, object]] = []
    for noise_kind in noise_kinds:
        for snr_target in snr_grid:
            for utterance, clean_with_lead in enumerate(signals):
                seed = 1000 * utterance + int((snr_target + 10.0) * 10) + 7
                noisy_with_lead, noise = add_noise(
                    clean_with_lead, snr_target, kind=noise_kind, seed=seed
                )

                # Oracle: profile taken from the true noise in the lead-in.
                cells = [
                    (
                        "oracle",
                        clean_with_lead,
                        "profile",
                        noisy_with_lead,
                        noise[:lead],
                    )
                ]
                # Hands-off: drop the lead-in, let minimum statistics find noise.
                clean_trimmed = clean_with_lead[lead:]
                if clean_trimmed.size > SAMPLE_RATE:
                    noisy_trimmed, _ = add_noise(
                        clean_trimmed, snr_target, kind=noise_kind, seed=seed
                    )
                    cells.append(("hands-off", clean_trimmed, "minimum", noisy_trimmed, None))

                for condition, clean, estimation, _noisy, profile in cells:
                    for row in evaluate_cell(
                        clean,
                        snr_target,
                        noise_kind,
                        seed,
                        noise_estimation=estimation,
                        profile=profile,
                    ):
                        row["condition"] = condition
                        row["noise_kind"] = noise_kind
                        row["input_snr_db_target"] = snr_target
                        row["utterance"] = utterance
                        rows.append(row)
            print(f"done: {noise_kind} noise at {snr_target:+.0f} dB")

    for row in rows:
        del row["input_snr_db"]
    write_outputs(summarize(rows), Path(args.out), source, len(signals))
    print(f"\nwrote {Path(args.out) / 'results.csv'} and {Path(args.out) / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
