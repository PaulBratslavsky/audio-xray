# Audio X-ray

**Live app:** https://paulbratslavsky.github.io/audio-xray/

An in-browser audio analyser, plus a Python script that uses madmom for more accurate chord detection.

## Web app (`index.html`)

Open `index.html` in a browser and drop in an audio file (WAV, MP3, FLAC, OGG, M4A). Everything runs locally; nothing is uploaded.

- **Chord progression:** chord timeline under the waveform, the most common 4-chord loop with Roman numerals, how much time each chord takes up, a chord-by-chord list and a copyable chord chart
- **Loudness:** integrated LUFS (ITU-R BS.1770 K-weighting and gating), loudness range, momentary/short-term max, sample peak, RMS, clipping, silence
- **Tempo:** spectral-flux onset autocorrelation
- **Key:** chroma matched against Krumhansl profiles
- **Spectrum:** log-frequency spectrogram, energy by band, spectral centroid and roll-off
- **Stereo:** goniometer, phase correlation, side/mid energy
- Plain-language notes on what stands out

The in-browser chord detector matches beat-length chroma against major and minor triads and smooths the result with Viterbi decoding. For more accurate results, import the madmom script's JSON output with **Import madmom JSON**.

## madmom chord script (`analyze_chords.py`)

```bash
pip install numpy scipy cython mido
pip install git+https://github.com/CPJKU/madmom.git
python analyze_chords.py song.wav                 # deep-chroma chord model
python analyze_chords.py song.wav --cnn           # CNN chord model
python analyze_chords.py song.mp3 -o out.json     # MP3 needs ffmpeg on PATH
```

It prints the key, tempo, the most common progression with Roman numerals, how much time each chord takes up and a chord chart. It also writes `<song>.chords.json`:

```json
{"key": "A minor", "bpm": 120.0, "progression": ["Am","F","C","G"],
 "chords": [{"start": 0.0, "end": 2.0, "label": "A:min", "name": "Am", "roman": "i"}]}
```
