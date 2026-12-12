# Benchmark results

Synthetic clean signals (0.5 s of leading silence), fixed seeds,
noise profile taken from the silent lead-in.

| Noise | Input SNR (dB) | Method | ΔSNR (dB) | SI-SDR (dB) |
|---|---|---|---|---|
| pink | -5 | Band-pass | +5.83 ± 0.92 | -0.41 ± 3.33 |
| pink | -5 | Spectral subtraction | +8.15 ± 1.30 | 2.54 ± 2.06 |
| pink | -5 | Wiener | +18.87 ± 4.82 | 13.53 ± 5.44 |
| pink | -5 | noisy input | +0.00 ± 0.00 | -5.02 ± 0.05 |
| pink | +0 | Band-pass | +5.54 ± 2.25 | 4.49 ± 4.34 |
| pink | +0 | Spectral subtraction | +9.26 ± 2.41 | 9.04 ± 2.67 |
| pink | +0 | Wiener | +18.84 ± 4.87 | 18.77 ± 5.02 |
| pink | +0 | noisy input | +0.00 ± 0.00 | -0.03 ± 0.06 |
| pink | +5 | Band-pass | +4.78 ± 4.01 | 8.87 ± 5.80 |
| pink | +5 | Spectral subtraction | +6.95 ± 1.76 | 11.88 ± 1.76 |
| pink | +5 | Wiener | +13.93 ± 4.19 | 18.92 ± 4.18 |
| pink | +5 | noisy input | +0.00 ± 0.00 | 5.01 ± 0.02 |
| pink | +10 | Band-pass | +3.56 ± 5.70 | 12.76 ± 7.30 |
| pink | +10 | Spectral subtraction | +6.54 ± 1.16 | 16.52 ± 1.17 |
| pink | +10 | Wiener | +13.91 ± 5.01 | 23.91 ± 5.01 |
| pink | +10 | noisy input | +0.00 ± 0.00 | 10.00 ± 0.01 |
| pink | +15 | Band-pass | +2.43 ± 7.55 | 16.66 ± 9.07 |
| pink | +15 | Spectral subtraction | +8.03 ± 2.09 | 23.02 ± 2.10 |
| pink | +15 | Wiener | +15.12 ± 4.23 | 30.13 ± 4.24 |
| pink | +15 | noisy input | +0.00 ± 0.00 | 14.99 ± 0.01 |
| white | -5 | Band-pass | +3.80 ± 0.68 | -2.56 ± 3.37 |
| white | -5 | Spectral subtraction | +9.46 ± 0.37 | 3.98 ± 0.63 |
| white | -5 | Wiener | +18.40 ± 1.66 | 13.42 ± 1.68 |
| white | -5 | noisy input | +0.00 ± 0.00 | -5.01 ± 0.08 |
| white | +0 | Band-pass | +3.36 ± 1.61 | 2.18 ± 3.95 |
| white | +0 | Spectral subtraction | +9.50 ± 0.43 | 9.32 ± 0.53 |
| white | +0 | Wiener | +18.36 ± 1.89 | 18.38 ± 1.89 |
| white | +0 | noisy input | +0.00 ± 0.00 | -0.02 ± 0.03 |
| white | +5 | Band-pass | +2.64 ± 3.05 | 6.68 ± 4.96 |
| white | +5 | Spectral subtraction | +9.42 ± 0.43 | 14.36 ± 0.46 |
| white | +5 | Wiener | +17.74 ± 1.90 | 22.74 ± 1.91 |
| white | +5 | noisy input | +0.00 ± 0.00 | 5.00 ± 0.01 |
| white | +10 | Band-pass | +1.73 ± 4.81 | 10.90 ± 6.47 |
| white | +10 | Spectral subtraction | +9.23 ± 0.41 | 19.21 ± 0.42 |
| white | +10 | Wiener | +17.08 ± 1.89 | 27.08 ± 1.89 |
| white | +10 | noisy input | +0.00 ± 0.00 | 10.00 ± 0.01 |
| white | +15 | Band-pass | +0.76 ± 6.74 | 14.98 ± 8.29 |
| white | +15 | Spectral subtraction | +9.27 ± 0.34 | 24.26 ± 0.35 |
| white | +15 | Wiener | +16.21 ± 1.61 | 31.23 ± 1.62 |
| white | +15 | noisy input | +0.00 ± 0.00 | 14.99 ± 0.01 |
