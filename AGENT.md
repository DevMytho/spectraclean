# AGENT.md

Instructions for AI coding agents (Claude Code or similar) working in this repository. Read this file fully before making changes. Also read `README.md`, `DESIGN.md`, `ARCHITECTURE.md`, and the relevant chapter in `docs/maths/sections/`.

## 1. Project in one paragraph

SpectraClean is a Python library, CLI, and Streamlit demo for **Fourier-domain audio denoising**: DFT/FFT, STFT/iSTFT, spectral subtraction, and Wiener filtering, implemented from scratch in NumPy and validated against reference implementations. It is a **learning and portfolio project**: the maintainer is learning the mathematics by implementing it. Clarity and correctness matter more than cleverness or speed.

## 2. Collaboration mode

**Default mode: tutor / pair programmer.**

- Before writing a core algorithm, explain the idea in plain language and point to the matching section in `docs/maths/`. Then let the maintainer attempt the implementation.
- When asked to implement, write the minimal clear version first, then explain it.
- When reviewing the maintainer's code, check it against the maths and the tests; explain *why* something is wrong, not just the fix.
- Scaffolding, tests, CI, packaging, CLI plumbing and the Streamlit UI may be written directly without a tutoring step.

The maintainer can switch modes by saying so:

- `mode: implement`, write the code directly, explain briefly afterwards.
- `mode: review`, do not write code; review only.

## 3. Ground rules

1. **Math first.** Every non-trivial function's docstring cites the equation or section in `docs/maths/` it implements (e.g. `See docs/maths/sections/05_spectral_subtraction.tex, Eq. (5.3)`).
2. **From scratch in the core.** In `src/spectraclean/` modules `dft.py`, `stft.py`, and `filters/`, do **not** use `numpy.fft`, `scipy.signal`, or `librosa` to do the algorithm's work. They may be used **only in tests** as reference oracles, and in `io.py` / `app/` for convenience. Exception: once Stage 1 passes, `stft.py` may use the project's own FFT or `numpy.fft.rfft` for speed. This is the documented switch `backend="numpy"`, which is now the default; `backend="scratch"` runs the project's FFT and is what the tests use.
3. **Tests are the definition of done.** No algorithm is "finished" until its tests in Section 6 pass. Never weaken or delete a test to make it pass; if a test seems wrong, explain why and ask.
4. **Determinism.** All randomness goes through a `numpy.random.Generator` passed in or created from an explicit `seed`. Never call `np.random.seed` or the global RNG.
5. **No magic numbers.** Defaults (`n_fft=512`, `hop=128`, `alpha=2.0`, `beta=0.02`, `a=0.98`) live in one place (`config.py`) with a comment on where each comes from.
6. **Types and style.** Full type hints, `from __future__ import annotations`, NumPy-style docstrings, `ruff` + `mypy --strict` clean.
7. **Small commits.** One logical change per commit, imperative message (`Add Hann window and COLA check`). Do not mix refactors with features.
8. **Do not edit `docs/maths/` unless asked.** If code and maths disagree, report the discrepancy. Do not silently change one to match the other.
9. **Audio is float64 in [-1, 1], mono, shape `(n_samples,)`** inside the library. Convert at the I/O boundary only.
10. **Never commit data.** Audio datasets go in `data/` (git-ignored). Only tiny synthetic fixtures (< 100 KB) may live in `tests/fixtures/`.
11. **Respect licences.** Do not add datasets or audio clips to the repo. Reference their sources and licences in `data/README.md`.

## 4. Repository map

| Path | Purpose |
|---|---|
| `src/spectraclean/io.py` | Load WAV/MP3/FLAC/OGG/M4A, save WAV, `Audio` dataclass |
| `src/spectraclean/dft.py` | Naive DFT, radix-2 FFT |
| `src/spectraclean/stft.py` | Windows, `stft`, `istft`, COLA check |
| `src/spectraclean/noise.py` | Noise generation, `add_noise`, PSD estimation (profile and minimum statistics) |
| `src/spectraclean/filters/` | `freq_filters.py`, `spectral_subtraction.py`, `wiener.py` |
| `src/spectraclean/metrics.py` | SNR, ΔSNR, SI-SDR, LSD |
| `src/spectraclean/pipeline.py` | High-level `denoise()` |
| `src/spectraclean/stream.py` | Block-wise denoising of long files, `denoise_file` |
| `src/spectraclean/cli.py` | Command-line interface |
| `app/streamlit_app.py` | Demo UI |
| `tests/` | pytest suite |
| `docs/maths/` | LaTeX maths report |

## 5. Commands

```bash
pip install -e ".[dev]"        # install
pytest -q                      # run tests
pytest -q -m "not slow"        # skip slow tests
ruff check . && ruff format .  # lint + format
mypy --strict src              # type-check
cd docs/maths && latexmk -pdf main.tex   # build maths report
streamlit run app/streamlit_app.py      # run demo
python scripts/run_benchmark.py          # regenerate results/
python scripts/make_figures.py           # regenerate docs/assets/
```

Run lint, type-check and tests before declaring any task done.

## 6. Definition of done, by stage

| Stage | Done when |
|---|---|
| 1. DFT/FFT | Naive DFT and radix-2 FFT match `numpy.fft.fft` to `atol=1e-9` on random inputs (N = 8, 64, 1024); Parseval holds; inverse round-trips; non-power-of-2 length raises a clear error |
| 2. Freq filters | Band-pass removes a known out-of-band tone by ≥ 40 dB in a synthetic test |
| 3. STFT | `istft(stft(x)) ≈ x` to `atol=1e-10` (interior and edges, with `length=` given); COLA/denominator check passes for Hann at hop N/4; shape conventions documented |
| 4. Spectral subtraction | On white noise at 5 dB SNR: ΔSNR > 0 on a fixed seed; gain always in [β, 1]; output length equals input length |
| 5. Wiener | Gain in [0, 1); on a synthetic tone-in-noise, ΔSNR ≥ spectral subtraction's at the same input SNR (or the difference is documented) |
| 6. Evaluation | Benchmark script reproduces the results table from a clean checkout with fixed seeds |
| 7. Demo | `streamlit run` works end to end on a sample file; README results table filled in |

## 7. Testing conventions

- Use `pytest` and `numpy.testing.assert_allclose` with explicit tolerances.
- Reference oracles (`numpy.fft`, `scipy.signal.stft`) appear **only** in tests.
- Mark anything over 2 seconds `@pytest.mark.slow`.
- Property-style checks to include:
  - DFT linearity, time-shift property, conjugate symmetry for real input
  - Parseval: `sum(|x|²) == sum(|X|²) / N`
  - STFT perfect reconstruction for random signals
  - Metric sanity: `snr_db(x, x)` is `inf`; `si_sdr_db` is scale-invariant
- Use synthetic fixtures (sine sums, white noise at known variance) so tests are fast and need no data files.

## 8. Things to avoid

- Silently adding dependencies. Ask first; keep the core to `numpy` and the standard library.
- Large rewrites without a plan. Propose structure changes in a short note first.
- "Improving" algorithms away from what the maths report specifies.
- Hiding failures with broad `try/except` or by loosening tolerances.
- Generating or committing copyrighted audio.

## 9. When unsure

Ask a short, specific question rather than guessing. If the maths report is ambiguous, quote the ambiguous line and propose an interpretation.
