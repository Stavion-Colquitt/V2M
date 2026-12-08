"""V2M v1 data prep: vocadito -> 100 fps frame arrays.

Dataset: vocadito (40 short excerpts of solo, monophonic singing; musicians' f0 + note labels).
License: CC BY 4.0, Zenodo record 10.5281/zenodo.5578807 (https://zenodo.org/records/5578807).
On disk: D:\\Datasets\\vocadito (58.5 MB zip, extracted).

Input : D:\\Datasets\\vocadito\\Audio\\vocadito_N.wav
        D:\\Datasets\\vocadito\\Annotations\\F0\\vocadito_N_f0.csv      (time, f0 Hz; 0 = unvoiced)
        D:\\Datasets\\vocadito\\Annotations\\Notes\\vocadito_N_notesA1.csv (start s, pitch Hz, dur s)
Output: C:\\Users\\stavi\\Projects\\v2m\\v1\\data\\vocadito\\vocadito_N.npz
        mel float16 (96,T), f0 float32 (T,), voiced uint8, onset uint8, offset uint8,
        notes float32 (N,3), dur, sr, fps
        C:\\Users\\stavi\\Projects\\v2m\\v1\\data\\split.json

Frames are 10 ms (hop 160 @ 16 kHz). Voicing/onset/offset come from the note annotations
(annotator A1, the same source as the training targets); the frame-level f0 annotation only
refines pitch inside voiced frames, so the two label sources cannot disagree about voicing.

Run: py -3.12 data_prep.py
"""
import glob
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import librosa
import numpy as np
import soundfile as sf

VOC = r"D:\Datasets\vocadito"
AUDIO = os.path.join(VOC, "Audio")
NOTE_DIR = os.path.join(VOC, "Annotations", "Notes")
F0_DIR = os.path.join(VOC, "Annotations", "F0")
PROJ = r"C:\Users\stavi\Projects\v2m\v1"
OUT = os.path.join(PROJ, "data", "vocadito")

SR = 16000
HOP = 160
NFFT = 512
NMELS = 96
FPS = SR // HOP          # 100


def load_floats(path):
    """Read a numeric CSV (comma or whitespace) that may have a header; keep the common column count."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(";", ",").replace("\t", ",").split(",")
            try:
                rows.append([float(p) for p in parts if p.strip() != ""])
            except ValueError:
                continue          # header or stray text
    if not rows:
        return np.zeros((0, 0), np.float64)
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows], np.float64)


def main():
    os.makedirs(OUT, exist_ok=True)
    files = glob.glob(os.path.join(AUDIO, "vocadito_*.wav"))
    files.sort(key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    if not files:
        raise SystemExit(f"no wav files in {AUDIO}")

    total = 0.0
    frames = 0
    for path in files:
        tid = int(os.path.basename(path).split("_")[1].split(".")[0])
        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")

        mel = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=NMELS,
            fmin=32.0, fmax=7600.0, power=2.0, center=True)
        logmel = np.log(np.maximum(mel, 1e-5)).astype(np.float16)   # (96, T)
        T = logmel.shape[1]
        t = np.arange(T) * HOP / SR

        notes = load_floats(os.path.join(NOTE_DIR, f"vocadito_{tid}_notesA1.csv"))
        if notes.shape[0] == 0 or notes.shape[1] < 3:
            raise SystemExit(f"missing note annotations for track {tid}")
        notes = notes[:, :3]

        voiced = np.zeros(T, np.uint8)
        onset = np.zeros(T, np.uint8)
        offset = np.zeros(T, np.uint8)
        f0 = np.zeros(T, np.float32)

        for s, pitch, dur in notes:
            i0 = int(round(float(s) * FPS))
            i1 = int(round((float(s) + float(dur)) * FPS))
            i0 = max(0, min(T - 1, i0))
            i1 = max(i0 + 1, min(T, i1))
            voiced[i0:i1] = 1
            f0[i0:i1] = float(pitch)
            onset[min(i0, T - 1)] = 1
            offset[min(i1 - 1, T - 1)] = 1

        f0csv = load_floats(os.path.join(F0_DIR, f"vocadito_{tid}_f0.csv"))
        if f0csv.shape[0] > 5 and f0csv.shape[1] >= 2:
            tt = f0csv[:, 0]
            ff = f0csv[:, 1]
            nz = ff > 0
            if nz.sum() > 5:
                logf = np.interp(t, tt[nz], np.log(ff[nz]), left=0.0, right=0.0)
                ok = (logf > 0) & (voiced > 0)
                f0[ok] = np.exp(logf[ok]).astype(np.float32)

        dur = len(y) / SR
        total += dur
        frames += T
        np.savez_compressed(
            os.path.join(OUT, f"vocadito_{tid}.npz"),
            mel=logmel, f0=f0, voiced=voiced, onset=onset, offset=offset,
            notes=notes.astype(np.float32), dur=np.float32(dur),
            sr=np.int32(SR), fps=np.int32(FPS))
        print(f"vocadito_{tid}: {dur:6.1f} s, {T} frames, {notes.shape[0]} notes, "
              f"voiced {100.0 * voiced.mean():.0f}%", flush=True)

    ids = [int(os.path.basename(p).split("_")[1].split(".")[0]) for p in files]
    dev = sorted([i for i in ids if i % 4 == 0])
    train = sorted([i for i in ids if i % 4 != 0])
    with open(os.path.join(PROJ, "data", "split.json"), "w", encoding="utf-8") as fh:
        json.dump({"train": train, "dev": dev, "fps": FPS, "sr": SR, "hop": HOP,
                   "n_mels": NMELS, "n_fft": NFFT,
                   "source": "vocadito (CC BY 4.0, zenodo 5578807)",
                   "rule": "dev = track_id % 4 == 0"}, fh, indent=1)

    print(f"\n{len(files)} clips, {total / 60.0:.1f} min audio, {frames} frames, "
          f"train {len(train)} / dev {len(dev)} ({', '.join('vocadito_%d' % i for i in dev)})",
          flush=True)


if __name__ == "__main__":
    main()
