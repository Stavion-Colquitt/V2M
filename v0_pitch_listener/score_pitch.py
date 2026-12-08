"""Offline baseline scorer for V2M v0 Pitch Listener (Queue item 2, see Model Catalog.md).

Same f0 tracker family and exactly the same note segmentation as the browser tool
(notes.js: tol 0.7 semitones, minDur 0.06 s, gap 0.08 s), so the baseline numbers
this produces describe the tool Stavion actually has.

Usage:
  python score_pitch.py --wav take.wav --ref ref_notes.txt --out out_dir [--f0 pyin|yin] [--hop 256]

Reference formats:
  .txt  one note per line, whitespace separated "onset offset pitch_hz" in seconds
        (mir_eval.io note format, the same as mir_eval's bundled note files)
  .mid  any MIDI file (read with pretty_midi); 440 Hz / A4 = MIDI 69

Outputs (in --out):
  est_notes.txt   estimated notes, same format as the reference
  est.mid         estimated notes as MIDI (480 PPQ, 120 BPM, same as notes.js)
  score.json      COn / COnP / COnPOff precision, recall, F-measure
"""

import argparse
import json
import os
import sys

import numpy as np


# ---------------------------------------------------------------- segmentation
# Faithful port of Segmenter in notes.js. Frame times must move forward.
class Segmenter:
    def __init__(self, tol=0.7, min_dur=0.06, gap=0.08):
        self.tol = tol
        self.min_dur = min_dur
        self.gap = gap
        self.notes = []
        self.cur = None        # {on, sum, n}
        self.pending = None    # {t0, sum, n}
        self.last_voiced = -1.0
        self.last_t = None

    def _close(self, off_t):
        c = self.cur
        if c is None:
            return
        if off_t - c["on"] >= self.min_dur:
            self.notes.append(
                {"on": c["on"], "off": off_t, "pitch": int(round(c["sum"] / c["n"]))}
            )
        self.cur = None

    def push(self, t, m):
        if self.last_t is not None and t <= self.last_t:
            return
        self.last_t = t
        if m is None:                      # unvoiced frame
            if self.cur is not None and t - self.last_voiced > self.gap:
                self._close(self.last_voiced)
            self.pending = None
            return
        self.last_voiced = t
        if self.cur is None:
            self.cur = {"on": t, "sum": m, "n": 1}
            self.pending = None
            return
        mean = self.cur["sum"] / self.cur["n"]
        if abs(m - mean) < self.tol:
            self.cur["sum"] += m
            self.cur["n"] += 1
            self.pending = None
            return
        if self.pending is not None and abs(m - self.pending["sum"] / self.pending["n"]) < self.tol:
            self.pending["sum"] += m
            self.pending["n"] += 1
            if t - self.pending["t0"] >= self.min_dur:
                p = self.pending
                self._close(p["t0"])
                self.cur = {"on": p["t0"], "sum": p["sum"], "n": p["n"]}
                self.pending = None
        else:
            self.pending = {"t0": t, "sum": m, "n": 1}

    def finish(self, t):
        if self.cur is not None:
            self._close(self.last_voiced if self.last_voiced > 0 else t)


# ---------------------------------------------------------------- f0 + notes
def track_f0(wav, mode="pyin", hop=256):
    import librosa

    y, sr = librosa.load(wav, sr=22050, mono=True)
    if mode == "pyin":
        f0, voiced, _ = librosa.pyin(
            y, fmin=60.0, fmax=1100.0, sr=sr, frame_length=2048, hop_length=hop
        )
        frame_t = librosa.times_like(f0, sr=sr, hop_length=hop)
        midi = np.where(voiced, librosa.hz_to_midi(np.where(f0 > 0, f0, 1.0)), np.nan)
    else:
        f0 = librosa.yin(y, fmin=60.0, fmax=1100.0, sr=sr, frame_length=2048, hop_length=hop)
        frame_t = librosa.times_like(f0, sr=sr, hop_length=hop)
        midi = librosa.hz_to_midi(np.where(np.isfinite(f0), f0, 1.0))
        midi = np.where(np.isfinite(f0), midi, np.nan)
    return y, sr, frame_t, midi


def notes_from_track(frame_t, midi, seg=None):
    seg = seg or Segmenter()
    for t, m in zip(frame_t, midi):
        seg.push(float(t), None if not np.isfinite(m) else float(m))
    seg.finish(float(frame_t[-1]) if len(frame_t) else 0.0)
    return seg.notes


# ---------------------------------------------------------------- io helpers
def write_est_text(notes, path):
    with open(path, "w", encoding="utf-8") as f:
        for n in sorted(notes, key=lambda x: x["on"]):
            f.write(f"{n['on']:.4f}\t{n['off']:.4f}\t{440.0 * 2 ** ((n['pitch'] - 69) / 12):.4f}\n")


def write_midi(notes, path, bpm=120):
    import mido

    ppq, ticks_per_sec = 480, 480 * 120 / 60
    msg_events = []
    for n in notes:
        a = int(round(n["on"] * ticks_per_sec))
        b = max(a + 1, int(round(n["off"] * ticks_per_sec)))
        p = max(0, min(127, int(n["pitch"])))
        msg_events.append((a, 1, mido.Message("note_on", note=p, velocity=90)))
        msg_events.append((b, 0, mido.Message("note_off", note=p, velocity=0)))
    msg_events.sort(key=lambda e: (e[0], e[1]))
    mid = mido.MidiFile(ticks_per_beat=ppq)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    last = 0
    for tick, _order, msg in msg_events:
        track.append(msg.copy(time=max(0, tick - last)))
        last = tick
    mid.save(path)


def load_reference(path):
    if path.lower().endswith((".mid", ".midi")):
        import pretty_midi

        pm = pretty_midi.PrettyMIDI(path)
        ons, offs, hz = [], [], []
        for inst in pm.instruments:
            for n in inst.notes:
                ons.append(n.start)
                offs.append(n.end)
                hz.append(pretty_midi.note_number_to_hz(n.pitch))
        order = np.argsort(ons)
        return np.array(ons)[order], np.array(offs)[order], np.array(hz)[order]
    # mir_eval >= 0.8 dropped io.load_notes, so parse the standard note format here:
    # "onset offset pitch_hz" per line (extra columns ignored).
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] < 3:
        raise ValueError(f"{path}: need onset, offset, pitch_hz per line")
    return data[:, 0], data[:, 1], data[:, 2]


# ---------------------------------------------------------------------- score
def score(ref_path, est_notes):
    import mir_eval

    r_on, r_off, r_hz = load_reference(ref_path)
    est = sorted(est_notes, key=lambda x: x["on"])
    e_on = np.array([n["on"] for n in est], dtype=float)
    e_off = np.array([n["off"] for n in est], dtype=float)
    e_hz = np.array([440.0 * 2 ** ((n["pitch"] - 69) / 12) for n in est], dtype=float)
    out = {"reference_notes": int(len(r_on)), "estimated_notes": int(len(e_on))}
    if len(e_on) == 0:
        out["error"] = "no notes estimated"
        return out
    # mir_eval 0.8 signature: (ref_intervals, ref_pitches, est_intervals, est_pitches, ...)
    s = mir_eval.transcription.evaluate(
        np.column_stack([r_on, r_off]),
        r_hz,
        np.column_stack([e_on, e_off]),
        e_hz,
        onset_tolerance=0.05,
        pitch_tolerance=50.0,
        offset_ratio=0.2,
        offset_min_tolerance=0.05,
    )

    def pick(d, *names):
        for nm in names:
            if nm in d:
                return float(d[nm])
        return float("nan")

    # mir_eval 0.8 returns a FLAT dict: Onset_* is COn, *_no_offset is COnP, the plain
    # Precision/Recall/F-measure is COnPOff. Older versions nested those under the
    # condition names, so support both.
    if "Precision" in s:
        triples = {
            "COn": ("Onset_Precision", "Onset_Recall", "Onset_F-measure"),
            "COnP": ("Precision_no_offset", "Recall_no_offset", "F-measure_no_offset"),
            "COnPOff": ("Precision", "Recall", "F-measure"),
        }
        for cond, (pn, rn, fn) in triples.items():
            out[cond] = {
                "precision": round(pick(s, pn), 4),
                "recall": round(pick(s, rn), 4),
                "f1": round(pick(s, fn), 4),
            }
    else:
        for cond in ("COn", "COnP", "COnPOff"):
            d = s[cond]
            out[cond] = {
                "precision": round(pick(d, "Precision"), 4),
                "recall": round(pick(d, "Recall"), 4),
                "f1": round(pick(d, "F-measure", "F_measure"), 4),
            }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="score_out")
    ap.add_argument("--f0", choices=["pyin", "yin"], default="pyin")
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--tol", type=float, default=0.7)
    ap.add_argument("--min-dur", type=float, default=0.06)
    ap.add_argument("--gap", type=float, default=0.08)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    _y, _sr, frame_t, midi = track_f0(a.wav, a.f0, a.hop)
    notes = notes_from_track(frame_t, midi, Segmenter(a.tol, a.min_dur, a.gap))
    write_est_text(notes, os.path.join(a.out, "est_notes.txt"))
    write_midi(notes, os.path.join(a.out, "est.mid"))
    result = score(a.ref, notes)
    result.update({"wav": a.wav, "ref": a.ref, "f0": a.f0, "hop": a.hop,
                   "tol": a.tol, "min_dur": a.min_dur, "gap": a.gap})
    with open(os.path.join(a.out, "score.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
