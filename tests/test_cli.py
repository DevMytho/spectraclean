"""End-to-end smoke tests of the CLI on synthetic WAV files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from spectraclean.io import save_audio


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "spectraclean", *args],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture()
def clean_wav(tmp_path: Path) -> Path:
    sample_rate = 16000
    t = np.arange(sample_rate) / sample_rate
    clean = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    path = tmp_path / "clean.wav"
    save_audio(path, clean, sample_rate)
    return path


def test_add_noise_denoise_eval(tmp_path: Path, clean_wav: Path) -> None:
    noisy = tmp_path / "noisy.wav"
    denoised = tmp_path / "denoised.wav"

    result = run_cli("add-noise", str(clean_wav), "-o", str(noisy), "--snr", "5", "--seed", "0")
    assert result.returncode == 0, result.stderr
    assert noisy.is_file()

    result = run_cli(
        "denoise",
        str(noisy),
        "-o",
        str(denoised),
        "--method",
        "specsub",
        "--noise-from",
        "0:0.2",
    )
    assert result.returncode == 0, result.stderr
    assert denoised.is_file()

    result = run_cli(
        "eval",
        "--clean",
        str(clean_wav),
        "--noisy",
        str(noisy),
        "--denoised",
        str(denoised),
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {
        "input_snr_db",
        "output_snr_db",
        "snr_improvement_db",
        "si_sdr_db",
        "lsd_db",
    }
    assert payload["input_snr_db"] == pytest.approx(5.0, abs=0.05)


def test_unknown_method_exits_with_bad_arguments(clean_wav: Path, tmp_path: Path) -> None:
    result = run_cli(
        "denoise", str(clean_wav), "-o", str(tmp_path / "out.wav"), "--method", "magic"
    )
    assert result.returncode == 2


def test_missing_input_exits_with_io_error(tmp_path: Path) -> None:
    result = run_cli("denoise", str(tmp_path / "missing.wav"), "-o", str(tmp_path / "out.wav"))
    assert result.returncode == 3
    assert "error:" in result.stderr


def test_denoise_without_a_profile_runs(clean_wav: Path, tmp_path: Path) -> None:
    result = run_cli(
        "denoise",
        str(clean_wav),
        "-o",
        str(tmp_path / "out.wav"),
        "--method",
        "wiener",
        "--block-seconds",
        "0",
    )
    assert result.returncode == 0, result.stderr
    assert "noise estimated from the signal" in result.stderr


def test_resample_and_normalize(clean_wav: Path, tmp_path: Path) -> None:
    from spectraclean.io import load_audio

    output = tmp_path / "resampled.wav"
    result = run_cli("denoise", str(clean_wav), "-o", str(output), "--sr", "8000", "--normalize")
    assert result.returncode == 0, result.stderr
    audio = load_audio(output)
    assert audio.sample_rate == 8000
    assert audio.samples.size == pytest.approx(8000, abs=2)
    assert float(np.max(np.abs(audio.samples))) <= 1.0


def test_batch_denoises_a_directory(clean_wav: Path, tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    for name in ("one.wav", "two.wav"):
        (source / name).write_bytes(clean_wav.read_bytes())
    output = tmp_path / "output"

    result = run_cli("batch", str(source), "-o", str(output), "--pattern", "*.wav")
    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in output.iterdir()) == ["one.wav", "two.wav"]


def test_eval_accepts_different_lengths(clean_wav: Path, tmp_path: Path) -> None:
    short = tmp_path / "short.wav"
    save_audio(short, np.zeros(8000), 16000)

    result = run_cli(
        "eval",
        "--clean",
        str(clean_wav),
        "--noisy",
        str(short),
        "--denoised",
        str(short),
        "--json",
    )
    assert result.returncode == 0, result.stderr
    assert "lengths differ" in result.stderr
    assert json.loads(result.stdout)["snr_improvement_db"] == 0.0


def test_bad_time_range_is_reported(clean_wav: Path, tmp_path: Path) -> None:
    result = run_cli(
        "denoise",
        str(clean_wav),
        "-o",
        str(tmp_path / "out.wav"),
        "--noise-from",
        "nonsense",
    )
    assert result.returncode == 2
    assert "--noise-from" in result.stderr
