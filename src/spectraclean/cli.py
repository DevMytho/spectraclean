"""Command-line interface (DESIGN.md section 4.2).

Commands::

    spectraclean add-noise  IN.wav -o OUT.wav --snr DB [--kind white|pink|file]
    spectraclean denoise    IN.wav -o OUT.wav --method METHOD [--noise-from START:END]
    spectraclean eval       --clean C.wav --noisy N.wav --denoised D.wav [--json]
    spectraclean spectrogram IN.wav -o OUT.png

Exit codes: ``0`` success, ``2`` bad arguments, ``3`` I/O error. Errors are
one readable line; a traceback appears only with ``--debug``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

from spectraclean import __version__, config
from spectraclean.io import Audio, load_audio, save_audio
from spectraclean.metrics import lsd, si_sdr_db, snr_db, snr_improvement_db
from spectraclean.noise import add_noise
from spectraclean.pipeline import REGISTRY, denoise

EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_IO = 3


class CLIError(Exception):
    """A one-line, user-facing error with its exit code."""

    def __init__(self, message: str, code: int = EXIT_BAD_ARGS) -> None:
        super().__init__(message)
        self.code = code


def _parse_time_range(text: str, sample_rate: int, n_samples: int) -> npt.NDArray[np.intp]:
    """Turn ``"START:END"`` in seconds into a sample slice."""
    try:
        start_text, end_text = text.split(":")
        start = float(start_text)
        end = float(end_text)
    except ValueError as exc:
        raise CLIError(f"--noise-from must look like START:END in seconds, got {text!r}") from exc
    if not 0.0 <= start < end:
        raise CLIError(f"--noise-from needs 0 <= START < END, got {text!r}")
    first = int(round(start * sample_rate))
    last = int(round(end * sample_rate))
    if first >= n_samples:
        raise CLIError(f"--noise-from starts after the end of the file: {text!r}")
    if last <= first:
        return np.zeros(0, dtype=np.intp)
    return np.arange(first, min(last, n_samples), dtype=np.intp)


def _noise_profile_from_args(
    args: argparse.Namespace, audio: Audio
) -> npt.NDArray[np.float64] | None:
    """Build the noise-only profile from ``--noise-file`` or ``--noise-from``."""
    if getattr(args, "noise_file", None):
        return np.asarray(load_audio(args.noise_file).samples, dtype=np.float64)
    if getattr(args, "noise_from", None):
        indices = _parse_time_range(args.noise_from, audio.sample_rate, audio.samples.size)
        return np.asarray(audio.samples[indices], dtype=np.float64)
    return None


def _add_common_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", required=True, help="output WAV path")


def build_parser() -> argparse.ArgumentParser:
    """Return the full argument parser."""
    parser = argparse.ArgumentParser(
        prog="spectraclean",
        description="Fourier-domain audio denoising: add noise, denoise, evaluate.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--debug", action="store_true", help="print a traceback on errors")
    subparsers = parser.add_subparsers(dest="command", required=True)

    add = subparsers.add_parser("add-noise", help="add synthetic noise at a target SNR")
    add.add_argument("input", help="clean input WAV")
    _add_common_output(add)
    add.add_argument("--snr", type=float, required=True, help="target SNR in dB")
    add.add_argument("--kind", choices=("white", "pink", "file"), default="white")
    add.add_argument("--noise-file", help="noise WAV, used with --kind file")
    add.add_argument("--seed", type=int, default=None, help="random seed")

    den = subparsers.add_parser("denoise", help="denoise a WAV file")
    den.add_argument("input", help="noisy input WAV")
    _add_common_output(den)
    den.add_argument("--method", choices=tuple(REGISTRY), default="wiener")
    den.add_argument(
        "--noise-from", help="noise-only region as START:END seconds (must contain no speech)"
    )
    den.add_argument("--noise-file", help="WAV containing noise only")
    den.add_argument("--n-fft", type=int, default=config.N_FFT)
    den.add_argument("--hop", type=int, default=config.HOP)
    den.add_argument("--alpha", type=float, default=config.ALPHA)
    den.add_argument("--beta", type=float, default=config.BETA)
    den.add_argument("--a", type=float, default=config.A)
    den.add_argument("--low-hz", type=float, default=config.BANDPASS_LOW_HZ)
    den.add_argument("--high-hz", type=float, default=config.BANDPASS_HIGH_HZ)

    ev = subparsers.add_parser("eval", help="compare clean, noisy and denoised files")
    ev.add_argument("--clean", required=True)
    ev.add_argument("--noisy", required=True)
    ev.add_argument("--denoised", required=True)
    ev.add_argument("--json", action="store_true", help="print machine-readable JSON")

    spec = subparsers.add_parser("spectrogram", help="write a spectrogram PNG")
    spec.add_argument("input", help="input WAV")
    _add_common_output(spec)
    spec.add_argument("--n-fft", type=int, default=config.N_FFT)
    spec.add_argument("--hop", type=int, default=config.HOP)
    return parser


def _run_add_noise(args: argparse.Namespace) -> int:
    audio = load_audio(args.input)
    noise = None
    if args.kind == "file":
        if not args.noise_file:
            raise CLIError("--kind file needs --noise-file")
        noise = load_audio(args.noise_file).samples
    noisy, _ = add_noise(audio.samples, args.snr, args.kind, noise=noise, seed=args.seed)
    save_audio(args.output, noisy, audio.sample_rate)
    print(
        f"wrote {args.output}: {args.kind} noise at {args.snr:+.1f} dB, "
        f"{audio.samples.size / audio.sample_rate:.2f} s"
    )
    return EXIT_OK


def _run_denoise(args: argparse.Namespace) -> int:
    audio = load_audio(args.input)
    profile = _noise_profile_from_args(args, audio)
    params = {
        "n_fft": args.n_fft,
        "hop": args.hop,
        "alpha": args.alpha,
        "beta": args.beta,
        "a": args.a,
        "low_hz": args.low_hz,
        "high_hz": args.high_hz,
    }
    cleaned = denoise(
        audio.samples, audio.sample_rate, args.method, noise_profile=profile, **params
    )
    save_audio(args.output, cleaned, audio.sample_rate)
    print(f"wrote {args.output}: method={args.method}, {cleaned.size} samples")
    return EXIT_OK


def _run_eval(args: argparse.Namespace) -> int:
    clean = load_audio(args.clean)
    noisy = load_audio(args.noisy)
    denoised = load_audio(args.denoised)
    if not (clean.samples.size == noisy.samples.size == denoised.samples.size):
        raise CLIError("clean, noisy and denoised files must have the same length")

    results = {
        "input_snr_db": snr_db(clean.samples, noisy.samples),
        "output_snr_db": snr_db(clean.samples, denoised.samples),
        "snr_improvement_db": snr_improvement_db(clean.samples, noisy.samples, denoised.samples),
        "si_sdr_db": si_sdr_db(clean.samples, denoised.samples),
        "lsd_db": lsd(clean.samples, denoised.samples),
    }
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"input SNR      {results['input_snr_db']:8.2f} dB")
        print(f"output SNR     {results['output_snr_db']:8.2f} dB")
        print(f"SNR improve    {results['snr_improvement_db']:+8.2f} dB")
        print(f"SI-SDR         {results['si_sdr_db']:8.2f} dB")
        print(f"LSD            {results['lsd_db']:8.2f} dB")
    return EXIT_OK


def _run_spectrogram(args: argparse.Namespace) -> int:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise CLIError("spectrogram needs matplotlib: pip install -e '.[app]'", EXIT_IO) from exc
    from spectraclean.stft import stft

    audio = load_audio(args.input)
    spectrum = stft(audio.samples, args.n_fft, args.hop)
    magnitude = 20.0 * np.log10(np.abs(spectrum) + config.EPS)
    figure, axis = plt.subplots(figsize=(8, 4))
    image = axis.imshow(
        magnitude,
        origin="lower",
        aspect="auto",
        extent=(0.0, audio.duration, 0.0, audio.sample_rate / 2.0),
        cmap="magma",
    )
    axis.set_xlabel("time (s)")
    axis.set_ylabel("frequency (Hz)")
    axis.set_title(Path(args.input).name)
    figure.colorbar(image, ax=axis, label="dB")
    figure.tight_layout()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)
    print(f"wrote {args.output}")
    return EXIT_OK


_COMMANDS = {
    "add-noise": _run_add_noise,
    "denoise": _run_denoise,
    "eval": _run_eval,
    "spectrogram": _run_spectrogram,
}


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except (OSError, ValueError) as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_IO if isinstance(exc, OSError) else EXIT_BAD_ARGS
    except Exception as exc:  # noqa: BLE001 - reported as one line, never swallowed
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_IO


if __name__ == "__main__":
    raise SystemExit(main())
