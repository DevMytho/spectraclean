"""Audio input and output, plus the ``Audio`` container.

Inside the library audio is always float64, mono, shape ``(n_samples,)`` and
range ``[-1, 1]`` (AGENT.md rule 9). Conversion happens only at this boundary.
WAV files are read with the standard-library ``wave`` module, so the core has
no I/O dependency. 32-bit float WAVs are read through ``soundfile`` when that
optional package is installed. Compressed files (MP3, FLAC, OGG, M4A) are
decoded with the external ``ffmpeg`` program.

Long files are read and written in blocks with :func:`iter_audio_blocks` and
:class:`WavWriter`, so denoising does not need the whole signal in memory.
Output is always 16-bit PCM WAV.
"""

from __future__ import annotations

import subprocess
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt

RealArray = npt.NDArray[np.float64]

#: File types decoded through ``ffmpeg`` instead of the standard-library WAV reader.
COMPRESSED_SUFFIXES = frozenset({".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"})


@dataclass(frozen=True)
class Audio:
    """Mono audio: ``samples`` (float64, ``[-1, 1]``) and ``sample_rate`` in Hz."""

    samples: npt.NDArray[np.float64]
    sample_rate: int

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.samples.ndim != 1:
            raise ValueError(f"samples must be 1-D, got shape {self.samples.shape}")

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.samples.size / self.sample_rate


def load_audio(path: str | Path, sr: int | None = None) -> Audio:
    """Load an audio file as mono float64 audio.

    WAV is read directly. MP3, FLAC, OGG, OPUS, M4A and AAC are decoded with
    ``ffmpeg``, which must be on ``PATH``.

    Args:
        path: path to an audio file.
        sr: optional target sample rate. When given and different from the
            file rate, the signal is resampled (polyphase, see :func:`resample`).

    Raises:
        OSError: if the file cannot be read, or needs a decoder that is missing.
        ValueError: if the file is not PCM or float WAV.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise OSError(f"file not found: {file_path}")
    if file_path.suffix.lower() in COMPRESSED_SUFFIXES:
        with temporary_wav(file_path) as decoded:
            samples, rate = _read_pcm_wav(decoded)
    else:
        try:
            samples, rate = _read_pcm_wav(file_path)
        except (wave.Error, EOFError) as exc:
            samples, rate = _read_float_wav(file_path, exc)

    if sr is not None and sr != rate:
        samples = resample(samples, rate, sr)
        rate = sr
    return Audio(samples=np.asarray(samples, dtype=np.float64), sample_rate=rate)


@contextmanager
def temporary_wav(path: str | Path) -> Iterator[Path]:
    """Yield a WAV path for ``path``; compressed input is decoded to a temp file."""
    file_path = Path(path)
    if file_path.suffix.lower() not in COMPRESSED_SUFFIXES:
        yield file_path
        return
    with tempfile.TemporaryDirectory(prefix="spectraclean-") as directory:
        yield decode_to_wav(file_path, Path(directory) / "decoded.wav")


def decode_to_wav(path: str | Path, output: str | Path) -> Path:
    """Decode any supported audio file to mono 16-bit WAV with ``ffmpeg``.

    Raises:
        OSError: if ``ffmpeg`` is missing or cannot decode the file.
    """
    source = Path(path)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(source),
        "-ac",
        "1",
        "-f",
        "wav",
        str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise OSError(
            f"{source}: {source.suffix} needs the 'ffmpeg' program on PATH to decode; "
            "install ffmpeg or convert the file to WAV"
        ) from exc
    if result.returncode != 0 or not destination.is_file():
        lines = [line for line in result.stderr.strip().splitlines() if line]
        detail = lines[-1] if lines else f"exit code {result.returncode}"
        raise OSError(f"{source}: ffmpeg could not decode the file: {detail}")
    return destination


def wav_info(path: str | Path) -> tuple[int, int]:
    """Return ``(sample_rate, n_samples)`` of a WAV file, reading only the header."""
    with wave.open(str(path), "rb") as handle:
        return int(handle.getframerate()), int(handle.getnframes())


def iter_wav_blocks(path: str | Path, block_samples: int) -> Iterator[RealArray]:
    """Yield mono float blocks of at most ``block_samples`` samples from a WAV."""
    if block_samples <= 0:
        raise ValueError(f"block_samples must be positive, got {block_samples}")
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        while True:
            raw = handle.readframes(block_samples)
            if not raw:
                break
            yield _pcm_bytes_to_float(raw, width, channels)


def iter_audio_blocks(
    path: str | Path, block_samples: int, sr: int | None = None
) -> Iterator[RealArray]:
    """Yield mono float blocks from a WAV, MP3, FLAC, OGG or M4A file.

    Args:
        path: input file.
        block_samples: maximum block length at the *source* sample rate.
        sr: target sample rate. Resampling happens per block, so use a block
            roughly one second long or more; boundaries are close but not
            sample-exact.

    Raises:
        OSError: if the file cannot be read or decoded.
    """
    source = Path(path)
    if not source.is_file():
        raise OSError(f"file not found: {source}")
    with temporary_wav(source) as wav_path:
        rate, _ = wav_info(wav_path)
        for block in iter_wav_blocks(wav_path, block_samples):
            yield block if sr is None or sr == rate else resample(block, rate, sr)


def load_region(
    path: str | Path, start_seconds: float, end_seconds: float, sr: int | None = None
) -> Audio:
    """Load only ``start_seconds:end_seconds`` of a file, without reading it all.

    Useful to grab a noise-only region from a long recording. Blocks are read
    from disk and the region is resampled once, at the end.
    """
    if not 0.0 <= start_seconds < end_seconds:
        raise ValueError(f"need 0 <= start < end, got {start_seconds!r}:{end_seconds!r}")
    source = Path(path)
    if not source.is_file():
        raise OSError(f"file not found: {source}")
    with temporary_wav(source) as wav_path:
        rate, n_samples = wav_info(wav_path)
        first = int(round(start_seconds * rate))
        last = min(int(round(end_seconds * rate)), n_samples)
        if first >= n_samples or last <= first:
            return Audio(samples=np.zeros(0, dtype=np.float64), sample_rate=rate)

        collected: list[RealArray] = []
        position = 0
        block_samples = max(1, int(rate * 0.5))
        for block in iter_wav_blocks(wav_path, block_samples):
            block_end = position + block.size
            if block_end > first and position < last:
                lo = max(first - position, 0)
                hi = min(last - position, block.size)
                collected.append(block[lo:hi])
            position = block_end
            if position >= last:
                break

    samples = np.concatenate(collected) if collected else np.zeros(0, dtype=np.float64)
    if sr is not None and sr != rate:
        samples = resample(samples, rate, sr)
        rate = sr
    return Audio(samples=np.asarray(samples, dtype=np.float64), sample_rate=rate)


class WavWriter:
    """Write mono 16-bit PCM WAV incrementally, one block at a time."""

    def __init__(self, path: str | Path, sample_rate: int) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.samples_written = 0
        self._closed = False
        self._handle = wave.open(str(self.path), "wb")
        self._handle.setnchannels(1)
        self._handle.setsampwidth(2)
        self._handle.setframerate(self.sample_rate)

    def write(self, block: npt.ArrayLike) -> None:
        """Append one block of float samples in ``[-1, 1]``; values are clipped."""
        signal = np.asarray(block, dtype=np.float64).ravel()
        pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2")
        self._handle.writeframes(pcm.tobytes())
        self.samples_written += signal.size

    def close(self) -> None:
        """Close the file. Safe to call more than once."""
        if not self._closed:
            self._handle.close()
            self._closed = True

    def __enter__(self) -> WavWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _pcm_bytes_to_float(raw: bytes, width: int, channels: int) -> RealArray:
    """Convert little-endian PCM bytes to mono float64 samples."""
    if width not in (1, 2, 3, 4):
        raise ValueError(f"unsupported PCM sample width: {width} bytes")

    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        bytes_ = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        packed = bytes_[:, 0] | (bytes_[:, 1] << 8) | (bytes_[:, 2] << 16)
        signed = np.where(packed >= 1 << 23, packed - (1 << 24), packed)
        data = signed.astype(np.float64) / float(1 << 23)
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.asarray(data, dtype=np.float64)


def _read_pcm_wav(path: Path) -> tuple[RealArray, int]:
    """Read an integer PCM WAV with the standard library."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    return _pcm_bytes_to_float(raw, width, channels), int(rate)


def _read_float_wav(path: Path, cause: Exception) -> tuple[RealArray, int]:
    """Fallback reader for float WAV, via optional ``soundfile``."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError:
        raise OSError(
            f"{path}: not a PCM WAV, and 'soundfile' is not installed for float WAV"
        ) from cause
    data, rate = sf.read(str(path), always_2d=True, dtype="float64")
    return np.asarray(data.mean(axis=1), dtype=np.float64), int(rate)


def resample(samples: npt.ArrayLike, source_rate: int, target_rate: int) -> RealArray:
    """Resample by a rational factor.

    Uses ``scipy.signal.resample_poly`` when SciPy is installed, which applies
    an anti-aliasing filter. Without SciPy it falls back to linear
    interpolation, which is adequate for demos but dulls the top octave.
    """
    signal = np.asarray(samples, dtype=np.float64).ravel()
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate or signal.size == 0:
        return cast(RealArray, signal.copy())

    ratio = Fraction(target_rate, source_rate).limit_denominator(1000)
    try:
        from scipy.signal import resample_poly  # type: ignore[import-untyped]
    except ImportError:
        return _resample_linear(signal, source_rate, target_rate)
    return np.asarray(resample_poly(signal, ratio.numerator, ratio.denominator), dtype=np.float64)


def _resample_linear(samples: RealArray, source_rate: int, target_rate: int) -> RealArray:
    """Linear-interpolation fallback for :func:`resample`."""
    duration = samples.size / source_rate
    target_n = max(1, int(round(duration * target_rate)))
    source_positions = np.arange(samples.size) / source_rate
    target_positions = np.arange(target_n) / target_rate
    return np.asarray(np.interp(target_positions, source_positions, samples), dtype=np.float64)


def normalize_peak(samples: npt.ArrayLike, peak: float = 0.99) -> RealArray:
    """Scale samples so the largest absolute value is ``peak``.

    Leaves silent input unchanged. Use before writing when the denoised signal
    can exceed ``[-1, 1]`` and would otherwise be clipped.
    """
    if not 0.0 < peak <= 1.0:
        raise ValueError(f"peak must lie in (0, 1], got {peak}")
    signal = np.asarray(samples, dtype=np.float64).ravel()
    current = float(np.max(np.abs(signal))) if signal.size else 0.0
    if current <= 0.0:
        return cast(RealArray, signal.copy())
    return np.asarray(signal * (peak / current), dtype=np.float64)


def save_audio(path: str | Path, samples: npt.ArrayLike, sample_rate: int) -> None:
    """Write mono audio as a 16-bit PCM WAV.

    Args:
        path: output path; parent directories are created if needed.
        samples: float samples in ``[-1, 1]``; values are clipped.
        sample_rate: sampling rate in hertz.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    with WavWriter(path, sample_rate) as writer:
        writer.write(samples)
