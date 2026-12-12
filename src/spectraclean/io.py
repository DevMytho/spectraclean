"""WAV input and output, plus the ``Audio`` container.

Inside the library audio is always float64, mono, shape ``(n_samples,)`` and
range ``[-1, 1]`` (AGENT.md rule 9). Conversion happens only at this boundary.
WAV files are read with the standard-library ``wave`` module, so the core has
no I/O dependency. 32-bit float WAVs are read through ``soundfile`` when that
optional package is installed.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt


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
    """Load a WAV file as mono float64 audio.

    Args:
        path: path to a WAV file.
        sr: optional target sample rate. When given and different from the
            file rate, the signal is resampled by linear interpolation.

    Raises:
        OSError: if the file cannot be read as a supported WAV.
        ValueError: if the file is not PCM or float WAV.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise OSError(f"file not found: {file_path}")
    try:
        samples, rate = _read_pcm_wav(file_path)
    except (wave.Error, EOFError) as exc:
        samples, rate = _read_float_wav(file_path, exc)

    if sr is not None and sr != rate:
        samples = resample(samples, rate, sr)
        rate = sr
    return Audio(samples=np.asarray(samples, dtype=np.float64), sample_rate=rate)


def _read_pcm_wav(path: Path) -> tuple[npt.NDArray[np.float64], int]:
    """Read an integer PCM WAV with the standard library."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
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
    return data, int(rate)


def _read_float_wav(path: Path, cause: Exception) -> tuple[npt.NDArray[np.float64], int]:
    """Fallback reader for float WAV, via optional ``soundfile``."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError:
        raise OSError(
            f"{path}: not a PCM WAV, and 'soundfile' is not installed for float WAV"
        ) from cause
    data, rate = sf.read(str(path), always_2d=True, dtype="float64")
    return data.mean(axis=1), int(rate)


def resample(samples: npt.ArrayLike, source_rate: int, target_rate: int) -> npt.NDArray[np.float64]:
    """Linear-interpolation resampling; adequate for demos, not for analysis."""
    signal = np.asarray(samples, dtype=np.float64).ravel()
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate or signal.size == 0:
        return cast(npt.NDArray[np.float64], signal.copy())
    duration = signal.size / source_rate
    target_n = max(1, int(round(duration * target_rate)))
    source_positions = np.arange(signal.size) / source_rate
    target_positions = np.arange(target_n) / target_rate
    return cast(
        npt.NDArray[np.float64],
        np.asarray(np.interp(target_positions, source_positions, signal), dtype=np.float64),
    )


def save_audio(path: str | Path, samples: npt.ArrayLike, sample_rate: int) -> None:
    """Write mono audio as a 16-bit PCM WAV.

    Args:
        path: output path; parent directories are created if needed.
        samples: float samples in ``[-1, 1]``; values are clipped.
        sample_rate: sampling rate in hertz.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    signal = np.asarray(samples, dtype=np.float64).ravel()
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
