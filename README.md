# SpectraClean

**Fourier-domain audio denoising, built from the maths up.**

SpectraClean takes a noisy audio file, moves it into the frequency domain with the (short-time) Fourier transform, suppresses the noise using classical signal-processing estimators, and transforms it back. Every algorithm is derived on paper first (see [`docs/maths/`](docs/maths/) and the [research report PDF](docs/maths/main.pdf)), implemented from scratch in NumPy, and verified against reference implementations.

> **Status:** v0.2.0 — library, CLI, tests, benchmark, demo, streaming and a hands-off noise estimator are in place. See the [roadmap](#roadmap).

![Noisy spectrogram, denoised spectrogram and the Wiener gain mask](docs/assets/gain_mask.png)

---

## Why this project exists

Most denoising demos call a library and stop there. This project goes the other way:

1. Derive the method (DFT, STFT, spectral subtraction, Wiener filter).
2. Implement it yourself, with no `scipy.signal` shortcuts in the core.
3. Prove it works: unit tests against NumPy, plus measured SNR / SI-SDR improvements on a fixed benchmark.

The result is a small, well-tested library, a CLI, and a demo app, backed by a written mathematical report.

## Features

- Read WAV, MP3, FLAC, OGG and M4A (compressed input needs `ffmpeg` on `PATH`); write 16-bit WAV
- Polyphase resampling with SciPy, linear-interpolation fallback
- Synthetic noise at an exact target SNR (white, pink, or from a noise file)
- From-scratch **DFT / FFT**, **STFT / iSTFT** (weighted overlap-add, perfect reconstruction)
- Denoisers:
  - Frequency-domain band-pass / low-pass / high-pass (baseline)
  - **Spectral subtraction** (over-subtraction + spectral floor)
  - **Wiener filter** (decision-directed a priori SNR)
- Two noise estimators:
  - profile average over a noise-only region (Eq. 4.6);
  - **minimum statistics** over the pauses, so no noise-only lead-in is needed (Eqs. 4.7–4.10)
- Block-wise processing for long files, with a crossfade at each join
- Metrics: SNR, SNR improvement, SI-SDR, log-spectral distance
- CLI with single-file, batch, eval and spectrogram commands
- Streamlit app with before/after playback, spectrograms and the gain mask
- Reproducible benchmark on synthetic bursts or recorded speech, with two noise-estimation protocols

## Quickstart

```bash
git clone https://github.com/devmytho/spectraclean.git
cd spectraclean
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

For the demo app, plots and faster resampling:

```bash
pip install -e ".[dev,app]"
```

### CLI

Every command that reads audio accepts WAV, MP3, FLAC, OGG and M4A files; compressed formats
are decoded with `ffmpeg`. Output is always 16-bit WAV.

```bash
# 1. Make a noisy test file at 5 dB SNR
spectraclean add-noise clean.wav -o noisy.wav --snr 5 --kind white --seed 0

# 2. Denoise; with no --noise-from the noise comes from the pauses
spectraclean denoise noisy.mp3 -o denoised.wav --method wiener

# 3. Or give a known noise-only region (better when the file has no pauses)
spectraclean denoise noisy.wav -o denoised.wav --method wiener --noise-from 0.0:0.5

# 4. Long files are processed in 30 s blocks with a 0.5 s crossfade
spectraclean denoise long.mp3 -o long_clean.wav --block-seconds 30

# 5. Batch, resample, and peak-normalise
spectraclean batch data/noisy -o data/clean --pattern "*.wav"
spectraclean denoise noisy.wav -o out.wav --sr 16000 --normalize

# 6. Evaluate
spectraclean eval --clean clean.wav --noisy noisy.wav --denoised denoised.wav
```

`eval` compares the first N samples when the files differ in length, and says so.

### Python API

```python
from spectraclean.io import load_audio, save_audio
from spectraclean.noise import add_noise
from spectraclean.filters import Wiener
from spectraclean.metrics import snr_improvement_db, si_sdr_db

clean = load_audio("clean.wav")
noisy, _ = add_noise(clean.samples, snr_db=5.0, kind="white", seed=0)

# Hands-off: noise estimated from the pauses (needs pauses!)
den = Wiener(noise_estimation="minimum")
est = den(noisy, clean.sample_rate)

# With a known noise-only region instead:
den = Wiener()
est = den(noisy, clean.sample_rate, noise_profile=noisy[: int(0.5 * clean.sample_rate)])

print(snr_improvement_db(clean.samples, noisy, est))
print(si_sdr_db(clean.samples, est))
```

## How it works (60-second version)

1. **STFT.** Slice the signal into overlapping, windowed frames and take the DFT of each, giving a time-frequency matrix `Y[m, k]`.
2. **Noise estimate.** Get the noise power per bin, `λ_d[k]`, from a noise-only region, or from a low quantile of the smoothed power over time (minimum statistics).
3. **Gain.** Compute a gain `G[m, k] ∈ [0, 1]` per time-frequency bin, small where the bin looks like noise, near 1 where it looks like signal.
   - Spectral subtraction: `G = max( sqrt(1 − α/γ), β )`
   - Wiener: `G = ξ / (1 + ξ)`
4. **Resynthesise.** Multiply `Y` by `G`, keep the noisy phase, inverse-STFT with overlap-add.

Full derivations, assumptions, and proofs are in the [maths report](docs/maths/) ([PDF](docs/maths/main.pdf)).

**Limit of the hands-off estimator:** it needs pauses. On a continuous tone or a sustained note there is no quiet moment, so the estimate includes signal and the output is over-suppressed. Give `--noise-from` in that case. The menu documents both choices.

## Results

Synthetic syllable-like bursts, 5 utterances per cell, mean over white and pink noise. Full
breakdown, including standard deviations and SI-SDR: [`results/summary.md`](results/summary.md).
Regenerate with `python scripts/run_benchmark.py`. If `data/` holds recorded clips, the script
uses them instead of synthetic signals.

ΔSNR (dB), hands-off noise estimate (no noise-only lead-in):

| Method | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB |
|---|---|---|---|---|---|
| Band-pass | +4.8 | +4.5 | +3.7 | +2.4 | +1.6 |
| Spectral subtraction | +7.6 | +7.3 | +7.4 | +7.4 | +7.2 |
| Wiener | +14.5 | +13.3 | +12.2 | +11.0 | +8.3 |

ΔSNR (dB), oracle noise profile from a noise-only lead-in:

| Method | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB |
|---|---|---|---|---|---|
| Band-pass | +4.8 | +4.5 | +3.7 | +2.6 | +1.6 |
| Spectral subtraction | +8.9 | +9.5 | +8.3 | +7.9 | +8.6 |
| Wiener | +19.0 | +18.1 | +15.1 | +14.0 | +13.3 |

The gap between the two tables is the price of removing the noise-only-profile assumption. These
signals are still synthetic: tones, sweeps and harmonic stacks. They show the methods work on
known signals; they are not a claim about natural speech. Put recorded speech in `data/` and
rerun the script to get numbers for it.

## Repository layout

```
spectraclean/
├── README.md          # this file
├── AGENT.md           # instructions for AI coding agents working in this repo
├── DESIGN.md          # product design: goals, UX, API, evaluation protocol
├── ARCHITECTURE.md    # modules, data flow, testing, CI
├── requirements.txt   # runtime packages for Streamlit Cloud
├── packages.txt       # system packages for Streamlit Cloud (ffmpeg)
├── docs/maths/        # LaTeX maths report (main.tex, notation.tex, sections/)
├── docs/assets/       # README figures
├── src/spectraclean/  # library code
├── app/               # Streamlit demo
├── scripts/           # benchmark and figure scripts
├── tests/             # pytest suite
├── results/           # results.csv and summary.md, reproduced by the benchmark
├── notebooks/         # exploration and figures
└── data/              # local datasets (git-ignored)
```

## Building the maths report

Requires a TeX distribution with `latexmk`. CI builds it on every push, so it cannot break
unnoticed.

```bash
cd docs/maths
latexmk -pdf main.tex
```

A prebuilt PDF is committed at [`docs/maths/main.pdf`](docs/maths/main.pdf).

## Deployment (Streamlit Community Cloud)

The app is `app/streamlit_app.py`. Two small files make the cloud build work:

- `requirements.txt` installs NumPy, SciPy, Streamlit, Matplotlib and this package.
- `packages.txt` asks the image for `ffmpeg`, so MP3 uploads decode.

Steps:

1. Push the repository to GitHub (the free plan needs a public repo).
2. On [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Pick the repository, branch `main`, and main file path `app/streamlit_app.py`.
4. Deploy. Every push to `main` redeploys automatically.

The app writes uploads to `/tmp`, which the cloud image allows. No secrets are needed.

To run the same app anywhere else:

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Roadmap

- [x] **Stage 0: Setup.** Repo, `pyproject.toml`, CI, WAV loading, CLI skeleton.
- [x] **Stage 1: DFT/FFT from scratch.** Naive DFT, radix-2 FFT, tests against `numpy.fft`.
- [x] **Stage 2: Frequency filters.** Band-pass, low-pass and high-pass baselines.
- [x] **Stage 3: STFT / iSTFT.** Windowing, COLA check, perfect-reconstruction test.
- [x] **Stage 4: Spectral subtraction.** Noise PSD estimate, over-subtraction, floor.
- [x] **Stage 5: Wiener filter.** Decision-directed a priori SNR.
- [x] **Stage 6: Evaluation.** Benchmark across SNRs and noise types; results table.
- [x] **Stage 7: Demo + write-up.** Streamlit app, maths report, polished README.
- [x] **Stage 8: v0.2 hardening.**
  - [x] Minimum-statistics noise estimate, no noise-only lead-in needed
  - [x] NumPy STFT backend by default (7× faster than the scratch path); cached windows
  - [x] Block-wise processing with a crossfade for long files
  - [x] MP3, FLAC, OGG and M4A input via `ffmpeg`
  - [x] Polyphase resampling, `--sr`, batch mode, `--normalize`, unequal-length `eval`
  - [x] Real-speech benchmark path and two noise-estimation protocols
  - [x] Deployment files and CI check of the maths report
- [ ] *(Stretch)* wavelet denoising; a time-varying noise estimate; a small learned denoiser.

## References

- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed.
- S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction," *IEEE Trans. ASSP*, 1979.
- Y. Ephraim and D. Malah, "Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator," *IEEE Trans. ASSP*, 1984.
- R. Martin, "Spectral subtraction based on minimum statistics of channel power," *Signal Processing*, 1995.
- P. C. Loizou, *Speech Enhancement: Theory and Practice*.

## Author

Debasish Mishra ([@devmytho](https://github.com/devmytho))

## License

MIT. See [`LICENSE`](LICENSE).
