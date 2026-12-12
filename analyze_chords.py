#!/usr/bin/env python3
"""Chord progression analysis with madmom.

Detects chords (deep chroma + CRF), beats/tempo (RNN + DBN) and key (CNN),
prints a chord chart with Roman numerals and the most common progression,
and writes JSON that Audio X-ray can import ("Import madmom JSON").

Install:
    pip install numpy scipy cython mido
    pip install git+https://github.com/CPJKU/madmom.git

Usage:
    python analyze_chords.py song.wav
    python analyze_chords.py song.mp3 -o song.chords.json --cnn
(MP3 and other compressed formats need ffmpeg on PATH.)
"""
import argparse
import json
import sys
from collections import Counter

import numpy as np

PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NUMERALS_MAJOR = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
NUMERALS_MINOR = ["I", "bII", "II", "III", "#III", "IV", "#IV", "V", "VI", "#VI", "VII", "#VII"]


def parse_label(label):
    """'A:min' -> (9, 'min'); 'N' -> (None, None)."""
    if label in ("N", "X") or not label:
        return None, None
    root, _, quality = label.partition(":")
    pc = PC[root[0]] + root[1:].count("#") - root[1:].count("b")
    return pc % 12, (quality or "maj")


def short_name(label):
    root, quality = parse_label(label)
    if root is None:
        return "N.C."
    return PITCHES[root] + ("m" if quality == "min" else "")


def roman(label, key_root, key_mode):
    root, quality = parse_label(label)
    if root is None or key_root is None:
        return ""
    table = NUMERALS_MINOR if key_mode == "minor" else NUMERALS_MAJOR
    numeral = table[(root - key_root) % 12]
    return numeral.lower() if quality == "min" else numeral


def detect_chords(path, use_cnn):
    if use_cnn:
        from madmom.audio.chroma import CNNChordFeatureProcessor
        from madmom.features.chords import CRFChordRecognitionProcessor
        feats = CNNChordFeatureProcessor()(path)
    else:
        from madmom.audio.chroma import DeepChromaProcessor
        from madmom.features.chords import DeepChromaChordRecognitionProcessor as CRFChordRecognitionProcessor
        feats = DeepChromaProcessor()(path)
    segments = CRFChordRecognitionProcessor()(feats)
    return [{"start": round(float(s), 3), "end": round(float(e), 3), "label": str(l)} for s, e, l in segments]


def detect_beats(path):
    from madmom.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor
    act = RNNBeatProcessor()(path)
    beats = DBNBeatTrackingProcessor(fps=100)(act)
    bpm = float(60.0 / np.median(np.diff(beats))) if len(beats) > 1 else None
    return [round(float(b), 3) for b in beats], bpm


def detect_key(path):
    from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
    label = key_prediction_to_label(CNNKeyRecognitionProcessor()(path))  # e.g. "A minor"
    name, mode = label.split()
    root = (PC[name[0]] + name[1:].count("#") - name[1:].count("b")) % 12
    return label, root, mode


def common_loop(labels, size=4):
    """Most frequent run of `size` chords, rotation-invariant (so Am F C G == F C G Am)."""
    if len(labels) < size:
        return labels
    counts, first = Counter(), {}
    for i in range(len(labels) - size + 1):
        window = labels[i:i + size]
        canon = min(tuple(window[s:] + window[:s]) for s in range(size))
        counts[canon] += 1
        first.setdefault(canon, i)
    canon, n = max(counts.items(), key=lambda kv: (kv[1], -first[kv[0]]))
    i = first[canon]
    return labels[i:i + size] if n > 1 else labels[:size]


def fmt_time(t):
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", help="audio file (wav, flac, mp3 with ffmpeg, ...)")
    ap.add_argument("-o", "--output", help="write JSON here (default: <audio>.chords.json)")
    ap.add_argument("--cnn", action="store_true", help="use the CNN chord model instead of deep chroma")
    ap.add_argument("--no-beats", action="store_true", help="skip beat tracking")
    ap.add_argument("--no-key", action="store_true", help="skip key detection")
    ap.add_argument("--min-dur", type=float, default=0.3, help="ignore chords shorter than this (s) in the summary")
    args = ap.parse_args()

    print(f"Analysing {args.audio} …", file=sys.stderr)
    chords = detect_chords(args.audio, args.cnn)
    beats, bpm = ([], None) if args.no_beats else detect_beats(args.audio)
    key_label, key_root, key_mode = (None, None, None) if args.no_key else detect_key(args.audio)

    for c in chords:
        c["name"] = short_name(c["label"])
        c["roman"] = roman(c["label"], key_root, key_mode)

    played = [c for c in chords if c["label"] != "N" and c["end"] - c["start"] >= args.min_dur]
    seq = [c["label"] for c in played]
    loop = common_loop(seq)
    share = Counter()
    for c in played:
        share[c["label"]] += c["end"] - c["start"]
    total = sum(share.values()) or 1

    print()
    if key_label:
        print(f"Key:    {key_label}")
    if bpm:
        print(f"Tempo:  {bpm:.1f} BPM ({len(beats)} beats)")
    print(f"Chords: {len(played)} changes, {len(share)} distinct")
    print("Loop:   " + " – ".join(short_name(l) for l in loop)
          + (f"   ({' – '.join(roman(l, key_root, key_mode) for l in loop)})" if key_root is not None else ""))
    print("\nTime share:")
    for label, d in share.most_common(8):
        print(f"  {short_name(label):<5} {roman(label, key_root, key_mode):<6} {d / total * 100:5.1f}%")
    print("\nChart:")
    for c in chords:
        print(f"  {fmt_time(c['start']):>7}  {c['name']:<5} {c['roman']}")

    out = args.output or args.audio.rsplit(".", 1)[0] + ".chords.json"
    with open(out, "w") as f:
        json.dump({
            "source": "madmom " + ("CNN" if args.cnn else "deep chroma") + " chord recognition",
            "key": key_label, "bpm": round(bpm, 2) if bpm else None, "beats": beats,
            "progression": [short_name(l) for l in loop],
            "chords": chords,
        }, f, indent=1)
    print(f"\nWrote {out} — open it with “Import madmom JSON” in Audio X-ray.", file=sys.stderr)


if __name__ == "__main__":
    main()
