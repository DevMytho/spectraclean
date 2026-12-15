"""Block-wise denoising for long files.

A long recording is processed in overlapping blocks. Each block goes through
the normal denoiser, then adjacent outputs are crossfaded with a trapezoidal
weight (docs/maths/sections/03_windowing_stft.tex, remark on block processing).
The weights sum to one wherever blocks overlap, so the crossfade changes
nothing except at the block joins, where it hides the small gain mismatch
between neighbouring blocks.

Block processing trades a little accuracy at the joins for bounded memory and
a shorter delay before the first samples appear.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt

from spectraclean.io import (
    RealArray,
    WavWriter,
    iter_audio_blocks,
    iter_wav_blocks,
    temporary_wav,
    wav_info,
)
from spectraclean.pipeline import denoise


def crossfade_weights(length: int, fade: int, *, first: bool, last: bool) -> RealArray:
    """Trapezoidal weights for one block of ``length`` samples.

    The first ``fade`` samples ramp up (unless this is the first block) and
    the last ``fade`` samples ramp down (unless this is the last block).
    Adjacent blocks with a hop of ``length - fade`` then sum to one.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    if fade < 0 or fade > length:
        raise ValueError(f"fade must lie in [0, length], got {fade} and length {length}")
    weights = np.ones(length, dtype=np.float64)
    if fade == 0:
        return weights
    # Up-ramp (j + 1) / (F + 1) and down-ramp (F - j) / (F + 1) sum to one.
    ramp_up = (np.arange(fade, dtype=np.float64) + 1.0) / (fade + 1.0)
    ramp_down = np.arange(fade, 0, -1, dtype=np.float64) / (fade + 1.0)
    if not first:
        weights[:fade] = ramp_up
    if not last:
        weights[-fade:] = ramp_down
    return weights


def denoise_blocks(
    blocks: Iterable[npt.ArrayLike],
    sample_rate: int,
    method: str = "wiener",
    *,
    block_samples: int,
    fade_samples: int,
    noise_profile: npt.ArrayLike | None = None,
    **params: object,
) -> Iterator[RealArray]:
    """Denoise a stream of blocks and yield crossfaded output blocks.

    Args:
        blocks: input blocks; they are buffered into ``block_samples`` chunks.
        sample_rate: sampling rate in hertz.
        method: key of :data:`spectraclean.pipeline.REGISTRY`.
        block_samples: length of one processing block in samples.
        fade_samples: crossfade length; must satisfy ``0 <= fade < block_samples``.
        noise_profile: noise-only samples. ``None`` lets the denoiser estimate
            the noise from each block.
        **params: denoiser parameters.

    Yields:
        Output blocks in order; concatenating them gives the full signal.
    """
    if block_samples <= 0:
        raise ValueError(f"block_samples must be positive, got {block_samples}")
    if not 0 <= fade_samples < block_samples:
        raise ValueError(f"fade_samples must satisfy 0 <= fade < block_samples, got {fade_samples}")
    hop = block_samples - fade_samples

    pending: RealArray = np.zeros(0, dtype=np.float64)
    carry: RealArray = np.zeros(0, dtype=np.float64)
    first = True

    def process(block: RealArray, *, last: bool) -> RealArray:
        """Denoise one block, blend in the carry and return the samples to keep."""
        nonlocal carry, first
        estimate: RealArray = np.asarray(
            denoise(block, sample_rate, method, noise_profile=noise_profile, **params),
            dtype=np.float64,
        )
        weights: RealArray = crossfade_weights(block.size, fade_samples, first=first, last=last)
        weighted: RealArray = estimate * weights

        write_len = block.size if last else min(hop, block.size)
        out: RealArray = weighted[:write_len].copy()
        if carry.size:
            head = min(carry.size, out.size)
            out[:head] += carry[:head]

        carry = weighted[write_len:]
        first = False
        return out

    for chunk in blocks:
        fresh: RealArray = np.asarray(chunk, dtype=np.float64).ravel()
        if fresh.size == 0:
            continue
        pending = np.asarray(np.concatenate((pending, fresh)), dtype=np.float64)
        while pending.size >= 2 * block_samples:
            block = pending[:block_samples]
            pending = pending[hop:]
            yield process(block, last=False)

    if pending.size:
        yield process(pending, last=True)


def denoise_file(
    input_path: str | Path,
    output_path: str | Path,
    method: str = "wiener",
    *,
    noise_profile: npt.ArrayLike | None = None,
    block_seconds: float = 30.0,
    overlap_seconds: float = 0.5,
    sample_rate: int | None = None,
    **params: object,
) -> tuple[int, int]:
    """Denoise an audio file block by block and write a WAV.

    Args:
        input_path: WAV, MP3, FLAC, OGG or M4A input.
        output_path: WAV output.
        method: key of :data:`spectraclean.pipeline.REGISTRY`.
        noise_profile: optional noise-only samples for all blocks.
        block_seconds: processing block length, including the overlap.
        overlap_seconds: crossfade length between blocks.
        sample_rate: resample the output to this rate; ``None`` keeps the
            source rate.
        **params: denoiser parameters.

    Returns:
        ``(samples_written, sample_rate)``.
    """
    if block_seconds <= 0:
        raise ValueError("block_seconds must be positive")
    if not 0.0 <= overlap_seconds < block_seconds:
        raise ValueError("overlap_seconds must satisfy 0 <= overlap < block_seconds")

    source = Path(input_path)
    with temporary_wav(source) as wav_path:
        source_rate, _ = wav_info(wav_path)
        rate = sample_rate or source_rate
        block_samples = max(1, int(round(block_seconds * rate)))
        fade_samples = min(block_samples - 1, int(round(overlap_seconds * rate)))

        if rate == source_rate:
            blocks: Iterator[RealArray] = iter_wav_blocks(wav_path, block_samples)
        else:
            blocks = iter_audio_blocks(wav_path, block_samples, sr=rate)

        with WavWriter(output_path, rate) as writer:
            for block in denoise_blocks(
                blocks,
                rate,
                method,
                block_samples=block_samples,
                fade_samples=fade_samples,
                noise_profile=noise_profile,
                **params,
            ):
                writer.write(block)
            written = writer.samples_written
    return written, rate
