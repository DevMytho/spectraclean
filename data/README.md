# Data

Audio datasets are **not** committed to this repository. Put local copies in
this directory; everything here is git-ignored except this README.

The benchmark in `scripts/run_benchmark.py` needs no datasets: without audio it
uses synthetic syllable-like bursts. If you put clean clips here, the script
automatically uses them instead (any `.wav`, `.flac`, `.ogg`, `.mp3` or `.m4a`
file under `data/`, at least half of `--seconds` long).

Example:

```bash
mkdir -p data/speech
cp ~/LibriSpeech/dev-clean/*/*.flac data/speech/
python scripts/run_benchmark.py
```

The script resamples every clip to 16 kHz, keeps the first `--seconds` (2.5 s by
default) and scales the peak to 0.4. Clean speech is the honest test: synthetic
tones flatter frequency-domain denoisers.

## Suggested sources

| Use | Source | Licence |
|---|---|---|
| Clean speech | LibriSpeech (https://www.openslr.org/12) | CC BY 4.0 |
| Clean speech | VCTK (https://datashare.ed.ac.uk/handle/10283/3443) | CC BY 4.0 |
| Real noise | MUSAN (https://www.openslr.org/17) | CC BY 4.0 |
| Real noise | DEMAND (https://zenodo.org/record/1227121) | CC BY-SA 4.0 |

Check each dataset's licence before use and do not redistribute the audio.
