# ARCHITECTURE.md

Technical structure of SpectraClean. Product goals and UX live in `DESIGN.md`; maths lives in `docs/maths/`.

## 1. System context

```mermaid
flowchart LR
    U[User] --> CLI[CLI]
    U --> APP[Streamlit app]
    U --> API[Python API]
    CLI --> PIPE[pipeline.denoise]
    APP --> PIPE
    API --> PIPE
    PIPE --> IO[io: load / save WAV]
    PIPE --> STFT[stft / istft]
    PIPE --> NOISE[noise: PSD estimate]
    PIPE --> FILT[filters: gain rules]
    PIPE --> MET[metrics]
    STFT --> DFT[dft: FFT]
```

The library is the single source of truth. The CLI and the app are thin wrappers and contain no signal-processing logic.

## 2. Signal flow

```mermaid
flowchart LR
    A[noisy x] --> B[STFT: Y m,k]
    N[noise-only segment] --> C[noise PSD: λd k]
    B --> D[gain rule G m,k]
    C --> D
    D --> E[Ŝ = G · Y]
    E --> F[iSTFT: weighted overlap-add]
    F --> G2[denoised x̂]
```

1. **Analysis.** Frame, window, FFT → `Y[k, m]`, shape `(n_bins, n_frames)`.
2. **Noise model.** Average `|Y|²` over noise-only frames → `λ_d[k]`.
3. **Gain.** A `Denoiser` computes `G[k, m]` from `Y` and `λ_d` (and its own state, e.g. the previous frame for decision-directed Wiener).
4. **Synthesis.** `Ŝ = G * Y` (noisy phase retained), inverse FFT per frame, weighted overlap-add, trim to original length.

## 3. Module responsibilities

| Module | Responsibility | Depends on |
|---|---|---|
| `config.py` | Default constants with provenance comments | none |
| `io.py` | `Audio` dataclass; WAV/MP3/FLAC/OGG/M4A read, WAV write; block reader and writer; polyphase resample | `numpy`, stdlib `wave`, optional `scipy`/`soundfile`, `ffmpeg` |
| `dft.py` | Naive DFT, iterative radix-2 FFT/iFFT, `rfft`-style helper | `numpy` (arrays only) |
| `stft.py` | Window functions, `stft`, `istft`, WOLA denominator, COLA check | `dft`, `numpy.fft` (default backend) |
| `noise.py` | White/pink noise, `add_noise` to target SNR, `estimate_noise_psd`, `estimate_noise_psd_min_stats` | `stft` |
| `filters/base.py` | `Denoiser` protocol; shared analysis → gain → synthesis template | `stft`, `noise` |
| `filters/freq_filters.py` | Band-pass / low-pass / high-pass gain masks | `filters.base` |
| `filters/spectral_subtraction.py` | Over-subtraction gain with floor | `filters.base` |
| `filters/wiener.py` | Wiener gain, decision-directed a priori SNR | `filters.base` |
| `metrics.py` | SNR, ΔSNR, SI-SDR, LSD | `stft` |
| `pipeline.py` | `denoise(noisy, sr, method, **params)` facade | all of the above |
| `stream.py` | Block-wise denoising with a crossfade, `denoise_file` | `pipeline`, `io` |
| `cli.py` | Argument parsing, I/O, calls `pipeline` / `stream` / `metrics` | `pipeline`, `stream`, `io` |
| `app/streamlit_app.py` | UI only | `pipeline`, `metrics`, `io` |

**Dependency rule:** arrows point downward only. `dft` knows nothing about audio; `filters` know nothing about files; `cli` and `app` are the only modules that touch the file system or the UI.

## 4. Key interfaces and conventions

```python
@dataclass(frozen=True)
class Audio:
    samples: np.ndarray      # float64, shape (n,), range [-1, 1]
    sample_rate: int

class Denoiser(Protocol):
    def __call__(
        self,
        noisy: np.ndarray,
        sample_rate: int,
        *,
        noise_profile: np.ndarray,   # time-domain noise-only samples
    ) -> np.ndarray: ...             # same length as `noisy`
```

Conventions:

- **STFT layout:** `(n_bins, n_frames)`, `n_bins = n_fft // 2 + 1` (one-sided, real input).
- **Padding:** reflect-pad `n_fft // 2` on both ends so frame `m` is centred at `m * hop`; `istft(..., length=n)` trims back exactly.
- **Windows:** periodic Hann. WOLA synthesis divides by `Σ_m w²[n − mH]`, so perfect reconstruction does not depend on hand-tuned scaling.
- **Gain contract:** `G[k, m]` is real, `0 ≤ G ≤ 1`, same shape as `Y`.
- **Randomness:** `numpy.random.Generator`; functions accept `seed: int | None` or `rng`.
- **Errors:** invalid arguments raise `ValueError` with a message stating the constraint; no silent coercion.

### Extensibility

New denoisers (wavelet, learned model) implement the `Denoiser` protocol and register in a `REGISTRY: dict[str, type[Denoiser]]` consumed by `pipeline.denoise` and the CLI. No changes elsewhere are needed.

## 5. Repository layout

```
spectraclean/
├── pyproject.toml
├── README.md  AGENT.md  DESIGN.md  ARCHITECTURE.md
├── docs/maths/               # main.tex, notation.tex, sections/*.tex
├── src/spectraclean/
│   ├── __init__.py
│   ├── config.py  io.py  dft.py  stft.py  noise.py  metrics.py  pipeline.py  stream.py  cli.py
│   └── filters/
│       ├── __init__.py  base.py  freq_filters.py
│       ├── spectral_subtraction.py  wiener.py
├── app/streamlit_app.py
├── scripts/run_benchmark.py
├── tests/
│   ├── test_dft.py  test_stft.py  test_noise.py
│   ├── test_filters.py  test_metrics.py  test_cli.py
│   └── fixtures/            # tiny synthetic signals only
├── notebooks/
├── results/                 # results.csv, figures (committed, small)
├── data/                    # git-ignored; data/README.md lists sources + licences
└── .github/workflows/ci.yml
```

## 6. Testing strategy

| Layer | Approach |
|---|---|
| DFT/FFT | Compare with `numpy.fft` on random inputs; Parseval; linearity; shift property; conjugate symmetry |
| STFT | Round-trip error < 1e-10; denominator strictly positive; shape and length checks |
| Noise | Achieved SNR within 1e-9 dB of requested; same seed gives identical output |
| Filters | Gain bounds; known-tone and known-noise synthetic cases; idempotence on clean input (gain ≈ 1 where noise ≈ 0) |
| Metrics | `snr_db(x, x) = inf`; SI-SDR scale invariance; sign and monotonicity checks |
| CLI | Smoke tests via `subprocess` on synthetic WAVs: denoise, batch, eval, streamed output |
| Benchmark | `--quick` smoke test in CI; the full run is done before releases |

Oracles (`numpy.fft`, `scipy.signal`) are test-only dependencies.

## 7. Dependencies

- **Runtime (core):** `numpy` (stdlib `argparse` and `wave` for CLI and WAV)
- **Optional runtime:** `scipy` (polyphase resampling), `soundfile` (float WAV), `ffmpeg` binary (MP3 and other compressed input)
- **Demo extra:** `streamlit`, `matplotlib`
- **Dev:** `pytest`, `scipy` (oracle), `ruff`, `mypy`
- **Optional metrics:** `pesq`, `pystoi`

Install extras with `pip install -e ".[dev,app]"`.

## 8. Performance notes

- Target: denoise 30 s of 16 kHz audio in under 5 s with the NumPy backend. Met: STFT + iSTFT of 20 s takes 0.035 s with `backend="numpy"` against 0.250 s with the from-scratch FFT.
- `stft` defaults to `backend="numpy"`; the pure-Python radix-2 FFT stays available and is what the tests exercise.
- Windows and the WOLA denominator are cached; the weighted overlap-add uses `numpy.bincount` instead of a Python loop over frames.
- Memory: a 30 s clip at `n_fft=512, hop=128` is about 3.8k frames × 257 bins of `complex128` (roughly 16 MB); longer files are processed in blocks by `stream.py`.

## 9. CI/CD

GitHub Actions on push and PR:

1. Set up Python 3.10–3.12 matrix
2. `pip install -e ".[dev]"`
3. `ruff check .` and `ruff format --check .`
4. `mypy --strict src`
5. `pytest -q -m "not slow"`
6. `python scripts/run_benchmark.py --quick`, a benchmark smoke test
7. `latexmk -pdf docs/maths/main.tex`, uploading the PDF as an artifact; this job is required, so a broken report fails CI

## 10. Decisions log

| # | Decision | Reason |
|---|---|---|
| D1 | Implement DFT/FFT/STFT from scratch, NumPy-only core | Learning goal; transparency |
| D2 | One-sided STFT `(bins, frames)` | Matches common tooling; halves memory |
| D3 | Noisy phase reused for synthesis | Standard simplification; documented in the maths report |
| D4 | Denoisers share a base template (analysis → gain → synthesis) | Adding a method means writing only the gain rule |
| D5 | Streamlit for demo | Fastest path to an interactive, shareable UI; Tauri is a possible later port |
| D6 | Wiener and spectral subtraction both included | Direct comparison; the maths shows the link between them |
