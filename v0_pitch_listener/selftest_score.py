"""Smoke test for score_pitch.py: synthetic melody with known notes -> wav + reference,
then score it end to end. No third-party data, so it is license clean.

Run: python selftest_score.py
Expected: pyin and yin both recover every note (COn F1 ~ 1.0). Numbers are written
to selftest_out\\smoke_test.txt and printed.
"""

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "selftest_out")


def synth(notes, sr=22050, gap_s=0.12, dur_s=0.45, vibrato_hz=0.0, vibrato_cents=0.0):
    """notes: list of MIDI numbers. Returns audio and (onsets, offsets, hz)."""
    rng = np.random.default_rng(0)
    audio = []
    t = 0.0
    ons, offs, hz = [], [], []
    for midi in notes:
        n = int(round(dur_s * sr))
        tt = np.arange(n) / sr
        f0 = 440.0 * 2 ** ((midi - 69) / 12)
        if vibrato_hz > 0:
            cents = vibrato_cents * np.sin(2 * np.pi * vibrato_hz * tt)
            inst = f0 * 2 ** (cents / 1200.0)
            phase = 2 * np.pi * np.cumsum(inst) / sr
        else:
            phase = 2 * np.pi * f0 * tt
        env = np.minimum(1.0, tt / 0.02) * np.exp(-tt / 0.9)
        sig = sum(a * np.sin(k * phase) for k, a in ((1, 1.0), (2, 0.4), (3, 0.2), (4, 0.1)))
        sig = sig / np.max(np.abs(sig)) * env
        sig += 0.002 * rng.standard_normal(n)
        audio.append(sig)
        ons.append(t)
        offs.append(t + dur_s)
        hz.append(f0)
        silence = np.zeros(int(gap_s * sr))
        audio.append(silence)
        t += dur_s + gap_s
    return np.concatenate(audio).astype(np.float32), ons, offs, hz


def main():
    import soundfile as sf

    os.makedirs(OUT, exist_ok=True)
    melody = [57, 60, 64, 67, 69, 67, 64, 60]        # A3 C4 E4 G4 A4 G4 E4 C4
    audio, ons, offs, hz = synth(melody)
    wav = os.path.join(OUT, "smoke_melody.wav")
    sf.write(wav, audio, 22050)
    ref = os.path.join(OUT, "smoke_melody_ref.txt")
    with open(ref, "w", encoding="utf-8") as f:
        for on, off, h in zip(ons, offs, hz):
            f.write(f"{on:.4f}\t{off:.4f}\t{h:.4f}\n")

    results = {}
    for mode in ("pyin", "yin"):
        out_dir = os.path.join(OUT, "score_" + mode)
        cmd = [sys.executable, os.path.join(HERE, "score_pitch.py"),
               "--wav", wav, "--ref", ref, "--out", out_dir, "--f0", mode]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("FAILED", mode, p.returncode)
            print(p.stdout[-2000:])
            print(p.stderr[-3000:])
            return 1
        with open(os.path.join(out_dir, "score.json"), encoding="utf-8") as f:
            results[mode] = json.load(f)

    vib_audio, v_ons, v_offs, v_hz = synth([60, 62, 64, 65], vibrato_hz=5.5, vibrato_cents=35)
    vwav = os.path.join(OUT, "smoke_vibrato.wav")
    sf.write(vwav, vib_audio, 22050)
    vref = os.path.join(OUT, "smoke_vibrato_ref.txt")
    with open(vref, "w", encoding="utf-8") as f:
        for on, off, h in zip(v_ons, v_offs, v_hz):
            f.write(f"{on:.4f}\t{off:.4f}\t{h:.4f}\n")
    p = subprocess.run([sys.executable, os.path.join(HERE, "score_pitch.py"), "--wav", vwav,
                        "--ref", vref, "--out", os.path.join(OUT, "score_vibrato"), "--f0", "pyin"],
                       capture_output=True, text=True)
    if p.returncode == 0:
        with open(os.path.join(OUT, "score_vibrato", "score.json"), encoding="utf-8") as f:
            results["vibrato_pyin"] = json.load(f)
    else:
        print("vibrato run failed:", p.stderr[-1500:])

    lines = ["score_pitch.py smoke test (synthetic audio, no third-party data)",
             "melody A3 C4 E4 G4 A4 G4 E4 C4, 0.45 s notes, 0.12 s gaps, 4 harmonics + noise"]
    for k, v in results.items():
        if "COn" in v:
            lines.append(
                f"{k}: notes ref {v['reference_notes']} / est {v['estimated_notes']} | "
                f"COn F1 {v['COn']['f1']} P {v['COn']['precision']} R {v['COn']['recall']} | "
                f"COnP F1 {v['COnP']['f1']} | COnPOff F1 {v['COnPOff']['f1']}")
        else:
            lines.append(f"{k}: {v}")
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "smoke_test.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
