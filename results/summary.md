# Benchmark results

Clean signals: synthetic syllable-like bursts, 5 utterances per cell, fixed seeds.
Noise: white and pink, means over both. Full per-noise breakdown:
`results/results.csv`.

## Hands-off (minimum statistics, no noise-only lead-in)

| Input SNR (dB) | Method | ΔSNR (dB) | SI-SDR (dB) |
|---|---|---|---|
| -5 | Band-pass | +4.79 | -1.52 |
| -5 | Spectral subtraction | +7.59 | 1.71 |
| -5 | Wiener | +14.53 | 8.83 |
| -5 | noisy input | +0.00 | -4.94 |
| +0 | Band-pass | +4.47 | 3.39 |
| +0 | Spectral subtraction | +7.32 | 6.99 |
| +0 | Wiener | +13.29 | 13.23 |
| +0 | noisy input | +0.00 | 0.01 |
| +5 | Band-pass | +3.66 | 7.74 |
| +5 | Spectral subtraction | +7.43 | 12.28 |
| +5 | Wiener | +12.23 | 17.35 |
| +5 | noisy input | +0.00 | 5.00 |
| +10 | Band-pass | +2.43 | 11.63 |
| +10 | Spectral subtraction | +7.41 | 17.36 |
| +10 | Wiener | +11.04 | 21.22 |
| +10 | noisy input | +0.00 | 10.00 |
| +15 | Band-pass | +1.57 | 15.80 |
| +15 | Spectral subtraction | +7.19 | 22.22 |
| +15 | Wiener | +8.31 | 23.59 |
| +15 | noisy input | +0.00 | 15.00 |

## Oracle profile (noise-only lead-in, true noise PSD)

| Input SNR (dB) | Method | ΔSNR (dB) | SI-SDR (dB) |
|---|---|---|---|
| -5 | Band-pass | +4.82 | -1.47 |
| -5 | Spectral subtraction | +8.90 | 3.51 |
| -5 | Wiener | +18.97 | 13.81 |
| -5 | noisy input | +0.00 | -4.98 |
| +0 | Band-pass | +4.45 | 3.33 |
| +0 | Spectral subtraction | +9.46 | 9.30 |
| +0 | Wiener | +18.10 | 18.07 |
| +0 | noisy input | +0.00 | -0.02 |
| +5 | Band-pass | +3.71 | 7.77 |
| +5 | Spectral subtraction | +8.25 | 13.19 |
| +5 | Wiener | +15.07 | 20.06 |
| +5 | noisy input | +0.00 | 5.00 |
| +10 | Band-pass | +2.64 | 11.82 |
| +10 | Spectral subtraction | +7.92 | 17.90 |
| +10 | Wiener | +14.02 | 24.01 |
| +10 | noisy input | +0.00 | 10.00 |
| +15 | Band-pass | +1.56 | 15.79 |
| +15 | Spectral subtraction | +8.57 | 23.56 |
| +15 | Wiener | +13.31 | 28.31 |
| +15 | noisy input | +0.00 | 15.00 |
