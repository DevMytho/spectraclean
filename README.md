# SpectraClean

**Fourier-domain audio denoising, built from the maths up.**

SpectraClean takes a noisy audio file, moves it into the frequency domain with the (short-time) Fourier transform, suppresses the noise using classical signal-processing estimators, and transforms it back. Every algorithm is derived on paper first (see [`docs/maths/`](docs/maths/)), implemented from scratch in NumPy, and verified against reference implementations.

> **Status:** v0.1.0 — library, CLI, tests, benchmark and demo are in place. See the [roadmap](#roadmap).

---

## Why this project exists

Most denoising demos call a library and stop there. This project goes the other way:

1. Derive the method (DFT, STFT, spectral subtraction, Wiener filter).
2. Implement it yourself, with no `scipy.signal` shortcuts in the core.
3. Prove it works: unit tests against NumPy, plus measured SNR / SI-SDR improvements on a fixed benchmark.

The result is a small, well-tested library, a CLI, and a demo app, backed by a written mathematical report.

## Features

- Load/save WAV audio (mono), optional linear resampling
- Synthetic noise generation at an exact target SNR (white, pink, or from a noise file)
- From-scratch **DFT / FFT**, **STFT / iSTFT** (weighted overlap-add, perfect reconstruction)
- Denoisers:
  - Frequency-domain band-pass / low-pass / high-pass (baseline)
  - **Spectral subtraction** (over-subtraction + spectral floor)
  - **Wiener filter** (decision-directed a priori SNR)
  - *(stretch, not implemented)* wavelet soft-threshold denoising
- Metrics: SNR, SNR improvement, SI-SDR, log-spectral distance
- CLI and a Streamlit app with before/after playback, spectrograms and the gain mask
- Reproducible benchmark that regenerates [`results/`](results/)

## Quickstart

```bash
git clone https://github.com/devmytho/spectraclean.git
cd spectraclean
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

For the demo app and plots, install the extra dependencies:

```bash
pip install -e ".[dev,app]"
```

### CLI

```bash
# 1. Make a noisy test file at 5 dB SNR
spectraclean add-noise clean.wav -o noisy.wav --snr 5 --kind white --seed 0

# 2. Denoise, using the first 0.5 s as a noise-only profile
spectraclean denoise noisy.wav -o denoised.wav --method wiener --noise-from 0.0:0.5

# 3. Evaluate
spectraclean eval --clean clean.wav --noisy noisy.wav --denoised denoised.wav
```

### Python API

```python
from spectraclean.io import load_audio, save_audio
from spectraclean.noise import add_noise
from spectraclean.filters import Wiener, SpectralSubtraction
from spectraclean.metrics import snr_improvement_db, si_sdr_db

clean = load_audio("clean.wav")
noisy, _ = add_noise(clean.samples, snr_db=5.0, kind="white", seed=0)

den = Wiener(n_fft=512, hop=128, a=0.98)
est = den(noisy, clean.sample_rate, noise_profile=noisy[: int(0.5 * clean.sample_rate)])

print(snr_improvement_db(clean.samples, noisy, est))
print(si_sdr_db(clean.samples, est))
```

## How it works (60-second version)

1. **STFT.** Slice the signal into overlapping, windowed frames and take the DFT of each, giving a time-frequency matrix `Y[m, k]`.
2. **Noise profile.** Estimate the noise power per frequency bin, `λ_d[k]`, from a noise-only stretch.
3. **Gain.** Compute a gain `G[m, k] ∈ [0, 1]` per time-frequency bin, small where the bin looks like noise, near 1 where it looks like signal.
   - Spectral subtraction: `G = max( sqrt(1 − α/γ), β )`
   - Wiener: `G = ξ / (1 + ξ)`
4. **Resynthesise.** Multiply `Y` by `G`, keep the noisy phase, inverse-STFT with overlap-add.

Full derivations, assumptions, and proofs are in the [maths report](docs/maths/).

## Repository layout

```
spectraclean/
├── README.md          # this file
├── AGENT.md           # instructions for AI coding agents working in this repo
├── DESIGN.md          # product design: goals, UX, API, evaluation protocol
├── ARCHITECTURE.md    # modules, data flow, testing, CI
├── docs/maths/        # LaTeX maths report (main.tex, notation.tex, sections/)
├── src/spectraclean/  # library code
├── app/               # Streamlit demo
├── scripts/           # benchmark and helper scripts
├── tests/             # pytest suite
├── results/           # results.csv and summary.md, reproduced by the benchmark
├── notebooks/         # exploration and figures
└── data/              # local datasets (git-ignored)
```

## Building the maths report

Requires a TeX distribution with `latexmk`.

```bash
cd docs/maths
latexmk -pdf main.tex
```

A prebuilt PDF is committed at `docs/maths/main.pdf`.

## Roadmap

- [x] **Stage 0: Setup.** Repo, `pyproject.toml`, CI, WAV loading, CLI skeleton.
- [x] **Stage 1: DFT/FFT from scratch.** Naive DFT, radix-2 FFT, tests against `numpy.fft`.
- [x] **Stage 2: Frequency filters.** Band-pass, low-pass and high-pass baselines.
- [x] **Stage 3: STFT / iSTFT.** Windowing, COLA check, perfect-reconstruction test.
- [x] **Stage 4: Spectral subtraction.** Noise PSD estimate, over-subtraction, floor.
- [x] **Stage 5: Wiener filter.** Decision-directed a priori SNR.
- [x] **Stage 6: Evaluation.** Benchmark across SNRs and noise types; results table.
- [x] **Stage 7: Demo + write-up.** Streamlit app, maths report, polished README.
- [ ] *(Stretch)* wavelet denoising; compare with a small learned denoiser.

## Results

Synthetic clean signals, 5 utterances per cell, mean over white and pink noise,
noise profile from a 0.5 s noise-only lead-in. Full breakdown by noise type:
[`results/summary.md`](results/summary.md). Regenerate with
`python scripts/run_benchmark.py`.

| Method | Input SNR (dB) | ΔSNR (dB) | SI-SDR (dB) |
|---|---|---|---|
| Noisy input | −5 | 0.00 | −5.0 |
| Band-pass | −5 | +4.8 | −1.5 |
| Spectral subtraction | −5 | +8.8 | +3.3 |
| Wiener | −5 | +18.6 | +13.5 |
| Noisy input | 0 | 0.00 | 0.0 |
| Band-pass | 0 | +4.5 | +3.3 |
| Spectral subtraction | 0 | +9.4 | +9.2 |
| Wiener | 0 | +18.6 | +18.6 |
| Noisy input | 5 | 0.00 | +5.0 |
| Band-pass | 5 | +3.7 | +7.8 |
| Spectral subtraction | 5 | +8.2 | +13.1 |
| Wiener | 5 | +15.8 | +20.8 |
| Noisy input | 10 | 0.00 | +10.0 |
| Band-pass | 10 | +2.7 | +11.8 |
| Spectral subtraction | 10 | +7.9 | +17.9 |
| Wiener | 10 | +15.5 | +25.5 |
| Noisy input | 15 | 0.00 | +15.0 |
| Band-pass | 15 | +1.6 | +15.8 |
| Spectral subtraction | 15 | +8.7 | +23.6 |
| Wiener | 15 | +15.7 | +30.7 |

These numbers come from synthetic tones, sweeps and harmonic stacks. They
show the methods work on known signals; they are not a claim about natural
speech. The noise profile is taken from a noise-only lead-in, an oracle-ish
assumption discussed in `DESIGN.md`.

## References

- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed.
- S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction," *IEEE Trans. ASSP*, 1979.
- Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator," *IEEE Trans. ASSP*, 1984.
- P. C. Loizou, *Speech Enhancement: Theory and Practice*.

## Author

Debasish Mishra ([@devmytho](https://github.com/devmytho))

## License

MIT. See [`LICENSE`](LICENSE).
