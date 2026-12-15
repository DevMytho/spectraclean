"""Command-line interface (DESIGN.md section 4.2).

Commands::

    spectraclean add-noise  IN.{wav,mp3,...} -o OUT.wav --snr DB [--kind white|pink|file]
    spectraclean denoise    IN.{wav,mp3,...} -o OUT.wav --method METHOD [--noise-from START:END]
    spectraclean batch      IN_DIR -o OUT_DIR [same options as denoise]
    spectraclean eval       --clean C.wav --noisy N.wav --denoised D.wav [--json]
    spectraclean spectrogram IN.{wav,mp3,...} -o OUT.png

Input may be WAV, MP3, FLAC, OGG or M4A. WAV is read with the standard
library; the compressed formats are decoded with ``ffmpeg``. Output is WAV.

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
from spectraclean.io import (
    load_audio,
    load_region,
    normalize_peak,
    save_audio,
    temporary_wav,
    wav_info,
)
from spectraclean.metrics import lsd, si_sdr_db, snr_db, snr_improvement_db
from spectraclean.noise import add_noise
from spectraclean.pipeline import REGISTRY, denoise
from spectraclean.stream import denoise_file

EXIT_OK = 0
EXIT_BAD_ARGS = 2
EXIT_IO = 3

#: Audio extensions accepted by ``denoise`` and ``batch``.
INPUT_SUFFIXES = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac")


class CLIError(Exception):
    """A one-line, user-facing error with its exit code."""

    def __init__(self, message: str, code: int = EXIT_BAD_ARGS) -> None:
        super().__init__(message)
        self.code = code


def _parse_time_range(text: str) -> tuple[float, float]:
    """Turn ``"START:END"`` in seconds into a pair of floats."""
    try:
        start_text, end_text = text.split(":")
        start = float(start_text)
        end = float(end_text)
    except ValueError as exc:
        raise CLIError(f"--noise-from must look like START:END in seconds, got {text!r}") from exc
    if not 0.0 <= start < end:
        raise CLIError(f"--noise-from needs 0 <= START < END, got {text!r}")
    return start, end


def _source_rate(path: str) -> int:
    """Return the sample rate of any supported input file."""
    with temporary_wav(path) as wav_path:
        rate, _ = wav_info(wav_path)
    return rate


def _noise_profile(
    args: argparse.Namespace, input_path: str, target_rate: int
) -> npt.NDArray[np.float64] | None:
    """Build the noise-only profile from ``--noise-file`` or ``--noise-from``."""
    if getattr(args, "noise_file", None):
        return np.asarray(load_audio(args.noise_file, sr=target_rate).samples, dtype=np.float64)
    if getattr(args, "noise_from", None):
        start, end = _parse_time_range(args.noise_from)
        region = load_region(input_path, start, end, sr=target_rate)
        if region.samples.size == 0:
            raise CLIError(f"--noise-from is outside the file: {args.noise_from!r}")
        return np.asarray(region.samples, dtype=np.float64)
    return None


def _add_common_output(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-o", "--output", required=True, help="output WAV path")


def _add_sr(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sr", type=int, default=None, help="resample the input to this rate in hertz"
    )


def _add_denoise_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=tuple(REGISTRY), default="wiener")
    parser.add_argument(
        "--noise-from", help="noise-only region as START:END seconds (must contain no speech)"
    )
    parser.add_argument("--noise-file", help="audio file containing noise only")
    parser.add_argument(
        "--noise-estimation",
        choices=("auto", "profile", "minimum"),
        default="auto",
        help="auto: use a profile if given, else minimum statistics (needs pauses)",
    )
    parser.add_argument("--n-fft", type=int, default=config.N_FFT)
    parser.add_argument("--hop", type=int, default=config.HOP)
    parser.add_argument("--alpha", type=float, default=config.ALPHA)
    parser.add_argument("--beta", type=float, default=config.BETA)
    parser.add_argument("--a", type=float, default=config.A)
    parser.add_argument("--low-hz", type=float, default=config.BANDPASS_LOW_HZ)
    parser.add_argument("--high-hz", type=float, default=config.BANDPASS_HIGH_HZ)
    parser.add_argument(
        "--block-seconds",
        type=float,
        default=30.0,
        help="process in blocks of this many seconds; 0 reads the whole file",
    )
    parser.add_argument(
        "--overlap-seconds", type=float, default=0.5, help="crossfade between blocks"
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="scale the output peak to 0.99 (reads the whole file)",
    )
    _add_sr(parser)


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
    add.add_argument("input", help="clean input audio (WAV, MP3, FLAC, OGG, M4A)")
    _add_common_output(add)
    add.add_argument("--snr", type=float, required=True, help="target SNR in dB")
    add.add_argument("--kind", choices=("white", "pink", "file"), default="white")
    add.add_argument("--noise-file", help="noise audio file (WAV, MP3, ...), used with --kind file")
    add.add_argument("--seed", type=int, default=None, help="random seed")
    _add_sr(add)

    den = subparsers.add_parser("denoise", help="denoise an audio file")
    den.add_argument("input", help="noisy input audio (WAV, MP3, FLAC, OGG, M4A)")
    _add_common_output(den)
    _add_denoise_options(den)

    batch = subparsers.add_parser("batch", help="denoise every audio file in a directory")
    batch.add_argument("input", help="directory with noisy audio files")
    batch.add_argument("-o", "--output", required=True, help="output directory")
    batch.add_argument("--pattern", default="*", help="glob pattern, e.g. '*.wav'")
    batch.add_argument("--recursive", action="store_true", help="also scan subdirectories")
    _add_denoise_options(batch)

    ev = subparsers.add_parser("eval", help="compare clean, noisy and denoised files")
    ev.add_argument("--clean", required=True, help="clean reference audio")
    ev.add_argument("--noisy", required=True, help="noisy audio")
    ev.add_argument("--denoised", required=True, help="denoised audio")
    ev.add_argument("--json", action="store_true", help="print machine-readable JSON")

    spec = subparsers.add_parser("spectrogram", help="write a spectrogram PNG")
    spec.add_argument("input", help="input audio (WAV, MP3, FLAC, OGG, M4A)")
    _add_common_output(spec)
    spec.add_argument("--n-fft", type=int, default=config.N_FFT)
    spec.add_argument("--hop", type=int, default=config.HOP)
    _add_sr(spec)
    return parser


def _denoise_params(args: argparse.Namespace) -> dict[str, object]:
    """Collect the denoiser parameters from the parsed arguments."""
    return {
        "n_fft": args.n_fft,
        "hop": args.hop,
        "alpha": args.alpha,
        "beta": args.beta,
        "a": args.a,
        "low_hz": args.low_hz,
        "high_hz": args.high_hz,
        "noise_estimation": args.noise_estimation,
    }


def _run_add_noise(args: argparse.Namespace) -> int:
    audio = load_audio(args.input, sr=args.sr)
    noise = None
    if args.kind == "file":
        if not args.noise_file:
            raise CLIError("--kind file needs --noise-file")
        noise = load_audio(args.noise_file, sr=audio.sample_rate).samples
    noisy, _ = add_noise(audio.samples, args.snr, args.kind, noise=noise, seed=args.seed)
    save_audio(args.output, noisy, audio.sample_rate)
    print(
        f"wrote {args.output}: {args.kind} noise at {args.snr:+.1f} dB, "
        f"{audio.samples.size / audio.sample_rate:.2f} s"
    )
    return EXIT_OK


def _denoise_one(input_path: str, output_path: str, args: argparse.Namespace) -> tuple[int, int]:
    """Denoise one file; returns ``(samples, sample_rate)``."""
    profile = _noise_profile(args, input_path, _source_rate(input_path))

    if args.block_seconds > 0 and not args.normalize:
        return denoise_file(
            input_path,
            output_path,
            args.method,
            noise_profile=profile,
            block_seconds=args.block_seconds,
            overlap_seconds=args.overlap_seconds,
            sample_rate=args.sr,
            **_denoise_params(args),
        )

    audio = load_audio(input_path, sr=args.sr)
    cleaned = denoise(
        audio.samples,
        audio.sample_rate,
        args.method,
        noise_profile=profile,
        **_denoise_params(args),
    )
    peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
    if args.normalize:
        cleaned = normalize_peak(cleaned)
    if peak > 1.0:
        print(
            f"note: peak {peak:.2f} exceeds 1.0 and was clipped; use --normalize",
            file=sys.stderr,
        )
    save_audio(output_path, cleaned, audio.sample_rate)
    return cleaned.size, audio.sample_rate


def _run_denoise(args: argparse.Namespace) -> int:
    written, rate = _denoise_one(args.input, args.output, args)
    print(f"wrote {args.output}: method={args.method}, {written} samples at {rate} Hz")
    if args.noise_estimation in {"auto", "minimum"} and not args.noise_from:
        print(
            "note: noise estimated from the signal; if the result is over-suppressed, "
            "give a noise-only region with --noise-from",
            file=sys.stderr,
        )
    return EXIT_OK


def _run_batch(args: argparse.Namespace) -> int:
    source = Path(args.input)
    if not source.is_dir():
        raise CLIError(f"not a directory: {source}")
    pattern = args.pattern
    files = sorted(source.rglob(pattern) if args.recursive else source.glob(pattern))
    files = [path for path in files if path.is_file() and path.suffix.lower() in INPUT_SUFFIXES]
    if not files:
        raise CLIError(f"no audio files matching {pattern!r} in {source}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = output_dir / f"{path.stem}.wav"
        written, rate = _denoise_one(str(path), str(target), args)
        print(f"{path.name} -> {target.name}: {written} samples at {rate} Hz")
    print(f"denoised {len(files)} files into {output_dir}")
    return EXIT_OK


def _run_eval(args: argparse.Namespace) -> int:
    clean = load_audio(args.clean)
    noisy = load_audio(args.noisy)
    denoised = load_audio(args.denoised)
    if clean.sample_rate != denoised.sample_rate or noisy.sample_rate != denoised.sample_rate:
        raise CLIError("clean, noisy and denoised files must have the same sample rate")

    length = min(clean.samples.size, noisy.samples.size, denoised.samples.size)
    if len({clean.samples.size, noisy.samples.size, denoised.samples.size}) > 1:
        print(
            f"note: lengths differ; comparing the first {length} samples",
            file=sys.stderr,
        )
    reference = clean.samples[:length]
    noisy_samples = noisy.samples[:length]
    estimate = denoised.samples[:length]

    results = {
        "input_snr_db": snr_db(reference, noisy_samples),
        "output_snr_db": snr_db(reference, estimate),
        "snr_improvement_db": snr_improvement_db(reference, noisy_samples, estimate),
        "si_sdr_db": si_sdr_db(reference, estimate),
        "lsd_db": lsd(reference, estimate),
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

    audio = load_audio(args.input, sr=args.sr)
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
    "batch": _run_batch,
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
