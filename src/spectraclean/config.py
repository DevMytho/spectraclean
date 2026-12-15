"""Default constants, in one place, with provenance (AGENT.md rule 5).

Every default used by the library, the CLI and the app is defined here. The
numbers come from DESIGN.md section 5 and the maths report in ``docs/maths``.
"""

from __future__ import annotations

#: Analysis frame length in samples. 32 ms at 16 kHz, a typical speech frame
#: (DESIGN.md section 5).
N_FFT = 512

#: Hop between frames. 75 % overlap; periodic Hann at this hop has a constant
#: weighted-overlap-add denominator (docs/maths/sections/03_windowing_stft.tex).
HOP = 128

#: Analysis/synthesis window (periodic Hann, Eq. (3.2)).
WINDOW = "hann"

#: Over-subtraction factor for spectral subtraction (Eq. (5.4)).
ALPHA = 2.0

#: Spectral floor for spectral subtraction (Eq. (5.4)).
BETA = 0.02

#: Decision-directed smoothing factor for the Wiener filter (Eq. (6.8)).
A = 0.98

#: Floor on the a priori SNR for the Wiener filter (Eq. (6.8)).
XI_MIN = 1e-3

#: Default band-pass edges in hertz, a speech band baseline.
BANDPASS_LOW_HZ = 300.0
BANDPASS_HIGH_HZ = 3400.0

#: Sample rate assumed for speech evaluation (DESIGN.md section 5).
SAMPLE_RATE = 16000

#: Length of the default noise-only profile, in seconds. Assumes the recording
#: starts with noise only (assumption A3 in docs/maths/sections/04_noise_model.tex).
NOISE_PROFILE_SECONDS = 0.5

#: Time smoothing factor for the minimum-statistics noise estimate
#: (docs/maths/sections/04_noise_model.tex, Eq. 4.7).
NOISE_SMOOTHING = 0.85

#: Quantile of the smoothed power that stands in for the noise floor
#: (Eq. 4.8). Low enough to fall inside short speech pauses, high enough to
#: average over a few frames.
NOISE_QUIET_PERCENTILE = 5.0

#: Bias compensation for a low quantile of periodogram values (Eq. 4.10).
NOISE_MIN_BIAS = 1.9

#: Small constant that keeps divisions and logarithms finite.
EPS = 1e-12
