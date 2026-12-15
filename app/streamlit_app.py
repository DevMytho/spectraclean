"""Streamlit demo for SpectraClean (DESIGN.md section 4.3).

Run with::

    streamlit run app/streamlit_app.py

The app is a thin wrapper: all signal processing lives in the library. It
shows the gain mask, because that is the object the maths report derives.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import streamlit as st

from spectraclean import config
from spectraclean.io import Audio, load_audio
from spectraclean.metrics import lsd, si_sdr_db, snr_db, snr_improvement_db
from spectraclean.noise import add_noise
from spectraclean.pipeline import denoise, gain_mask
from spectraclean.stft import stft

METHOD_LABELS = {
    "wiener": "Wiener (decision-directed)",
    "specsub": "Spectral subtraction",
    "bandpass": "Band-pass baseline",
}


@st.cache_data(show_spinner=False)
def _synthetic_tone(sample_rate: int = 16000) -> np.ndarray:
    """A two-tone test signal with 0.5 s of leading silence."""
    t = np.arange(int(2.5 * sample_rate)) / sample_rate
    gate = (t >= 0.5).astype(np.float64)
    return gate * (0.30 * np.sin(2 * np.pi * 440.0 * t) + 0.20 * np.sin(2 * np.pi * 1200.0 * t))


def _spectrogram_figure(samples: np.ndarray, sample_rate: int, title: str):
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    spectrum = stft(samples)
    magnitude = 20.0 * np.log10(np.abs(spectrum) + config.EPS)
    figure, axis = plt.subplots(figsize=(7, 2.6))
    image = axis.imshow(
        magnitude,
        origin="lower",
        aspect="auto",
        extent=[0.0, samples.size / sample_rate, 0.0, sample_rate / 2.0],
        cmap="magma",
        vmin=float(np.percentile(magnitude, 5)),
        vmax=float(np.percentile(magnitude, 99.5)),
    )
    axis.set_title(title)
    axis.set_xlabel("time (s)")
    axis.set_ylabel("frequency (Hz)")
    figure.colorbar(image, ax=axis, label="dB")
    figure.tight_layout()
    return figure


def _wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode samples as a 16-bit PCM WAV in memory, for the audio players."""
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def main() -> None:
    st.set_page_config(page_title="SpectraClean", page_icon="🎚️", layout="wide")
    st.title("SpectraClean")
    st.caption("Fourier-domain audio denoising: spectral subtraction and Wiener filtering.")

    with st.sidebar:
        st.header("Input")
        upload = st.file_uploader(
            "Upload an audio file (WAV, MP3, FLAC, OGG or M4A)",
            type=["wav", "mp3", "flac", "ogg", "m4a"],
        )
        use_sample = st.checkbox("Use the built-in two-tone sample", value=upload is None)
        st.header("Noise")
        add_synthetic = st.checkbox("Add synthetic noise", value=use_sample)
        target_snr_db = st.slider("Target SNR (dB)", -5.0, 20.0, 5.0, 0.5)
        noise_kind = st.selectbox("Noise type", ["white", "pink"])
        seed = st.number_input("Seed", min_value=0, value=0, step=1)
        st.header("Method")
        method = st.selectbox(
            "Denoiser", list(METHOD_LABELS), format_func=lambda key: METHOD_LABELS[key]
        )
        n_fft = st.select_slider("Frame length (n_fft)", [256, 512, 1024], value=config.N_FFT)
        hop = n_fft // 4
        alpha = st.slider("Over-subtraction α", 1.0, 4.0, config.ALPHA, 0.1)
        beta = st.slider("Spectral floor β", 0.0, 0.2, config.BETA, 0.005)
        a = st.slider("Decision-directed a", 0.5, 0.995, config.A, 0.005)
        st.header("Noise estimate")
        noise_estimation = st.selectbox(
            "How to estimate the noise",
            ["auto", "profile", "minimum"],
            help=(
                "auto: use the profile below when it is enabled, else minimum statistics. "
                "minimum needs pauses in the audio; it fails on continuous tones."
            ),
        )
        use_profile = st.checkbox("Use the first N seconds as a noise profile", value=True)
        profile_seconds = st.slider("Use the first N seconds", 0.2, 2.0, 0.5, 0.1)
        if use_profile and noise_estimation == "minimum":
            st.caption("The profile is ignored because the estimator is set to minimum.")

    if upload is not None:
        suffix = Path(upload.name).suffix.lower() or ".wav"
        temporary = Path("/tmp") / f"spectraclean_input{suffix}"
        temporary.write_bytes(upload.getvalue())
        audio = load_audio(temporary)
        original_name = upload.name
    elif use_sample:
        audio = Audio(samples=_synthetic_tone(), sample_rate=16000)
        original_name = "synthetic two-tone sample"
    else:
        st.info("Upload an audio file or enable the built-in sample.")
        return

    st.caption(f"{original_name} · {audio.duration:.2f} s · {audio.sample_rate} Hz")

    clean = audio.samples
    if add_synthetic:
        noisy, _ = add_noise(clean, target_snr_db, kind=noise_kind, seed=int(seed))
        reference: np.ndarray | None = clean
    else:
        noisy = clean
        reference = None

    profile_samples = max(1, int(profile_seconds * audio.sample_rate))
    noise_profile = noisy[:profile_samples] if use_profile else None

    params = {
        "n_fft": n_fft,
        "hop": hop,
        "alpha": alpha,
        "beta": beta,
        "a": a,
        "noise_estimation": noise_estimation,
    }
    with st.spinner("Denoising…"):
        denoised = denoise(noisy, audio.sample_rate, method, noise_profile=noise_profile, **params)
        mask = gain_mask(noisy, audio.sample_rate, method, noise_profile=noise_profile, **params)

    left, middle, right = st.columns(3)
    with left:
        st.subheader("Original")
        st.audio(_wav_bytes(noisy, audio.sample_rate), format="audio/wav")
    with middle:
        st.subheader("Denoised")
        st.audio(_wav_bytes(denoised, audio.sample_rate), format="audio/wav")
    with right:
        st.subheader("Noise removed")
        st.audio(_wav_bytes(noisy - denoised, audio.sample_rate), format="audio/wav")

    st.subheader("Spectrograms")
    first, second = st.columns(2)
    with first:
        st.pyplot(_spectrogram_figure(noisy, audio.sample_rate, "Noisy input"))
    with second:
        st.pyplot(_spectrogram_figure(denoised, audio.sample_rate, "Denoised output"))

    st.subheader("Gain mask G[k, m]")
    st.caption("White means the bin is kept, black means it is suppressed.")
    st.image(
        np.clip(mask, 0.0, 1.0),
        clamp=True,
        caption=f"{mask.shape[0]} bins × {mask.shape[1]} frames",
    )

    st.subheader("Metrics")
    if reference is not None:
        table = {
            "Input SNR (dB)": snr_db(reference, noisy),
            "Output SNR (dB)": snr_db(reference, denoised),
            "ΔSNR (dB)": snr_improvement_db(reference, noisy, denoised),
            "SI-SDR (dB)": si_sdr_db(reference, denoised),
            "LSD (dB)": lsd(reference, denoised),
        }
        st.table({key: [round(value, 3)] for key, value in table.items()})
    else:
        st.caption("Add synthetic noise (or upload a clean reference) to see metrics.")

    st.download_button(
        "Download denoised WAV",
        data=_wav_bytes(denoised, audio.sample_rate),
        file_name="denoised.wav",
        mime="audio/wav",
    )


if __name__ == "__main__":
    main()
