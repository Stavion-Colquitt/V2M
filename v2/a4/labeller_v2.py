"""V2M v2 attempt 4 (a4): labeller v2 -- steadier notes, merged.

Reuses v1c's two-tracker agreement output. track() is IMPORTED from v1c\labeller.py (the
trackers are not rewritten) and the v1c clip npz files already hold that f0 / voiced mask,
so no audio is re-tracked; only the segmentation is new.

segment_v2:
  (a) kept f0 -> cents, smoothed with a 200 ms median filter (~one vibrato cycle)
  (b) new note on a voicing start, or a step >= 80 cents in the SMOOTHED pitch that
      persists >= 60 ms
  (c) merge neighbouring segments within 50 cents whose gap is < 80 ms
  (d) minimum note length 100 ms
  (e) note pitch = median of the RAW kept f0 in the segment; jitter gate measured on the
      SMOOTHED contour (so wide-vibrato notes survive)
  (f) per-note vibrato extent = p95 - p5 of the raw cents (p2p, robust)

Writes v2\a4\data\clips (new folder, never v1c data) and data\label_stats.csv.
Run: py -3.12 -u labeller_v2.py
"""
import csv
import json
import os
import sys
import time

import numpy as np

V1C = r"C:\Users\stavi\Projects\v2m\v1c"
sys.path.insert(0, V1C)
from labeller import track, FPS, SR, HOP          # noqa: E402  (reuse, do not rewrite)

PROJ = r"C:\Users\stavi\Projects\v2m\v2\a4"
SRC_CLIPS = os.path.join(V1C, "data", "clips")
SRC_STATS = os.path.join(V1C, "data", "label_stats.csv")
OUT = os.path.join(PROJ, "data", "clips")
LOGS = os.path.join(PROJ, "logs")
LOG = os.path.join(LOGS, "labeller_v2.log")

MED_WIN = 21        # 200 ms at 100 fps
STEP_C = 80.0       # cents
STEP_HOLD = 6       # 60 ms persistence
MERGE_C = 50.0
MERGE_GAP = 8       # 80 ms
MIN_LEN = 10        # 100 ms span
MIN_FRAMES = 5      # at least 50 ms of voiced frames
JITTER_C = 60.0     # median abs deviation of the SMOOTHED contour (cents)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _median_filter(x, w):
    try:
        from scipy.ndimage import median_filter
        return median_filter(x, size=int(w), mode="nearest")
    except Exception:
        pad = int(w) // 2
        xp = np.pad(x, pad, mode="edge")
        v = np.lib.stride_tricks.sliding_window_view(xp, int(w))
        return np.median(v, axis=1)


def smooth_cents(c, win=MED_WIN):
    """Median-filter a cents contour with NaN where unvoiced (linear fill across gaps)."""
    ok = np.isfinite(c)
    out = np.full(len(c), np.nan)
    if ok.sum() < 3:
        out[ok] = c[ok]
        return out
    idx = np.arange(len(c))
    filled = np.interp(idx, idx[ok], c[ok])
    w = int(win) | 1
    sm = _median_filter(filled, w)
    out[ok] = sm[ok]
    return out


def _med(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else None


def merge_segs(segs, sm):
    """Merge neighbours within MERGE_C cents whose gap is under MERGE_GAP frames."""
    segs = [[int(s[0]), int(s[1])] for s in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        out = [segs[0]]
        for s in segs[1:]:
            p = out[-1]
            gap = s[0] - p[1]
            pm, smed = _med(sm[p[0]:p[1]]), _med(sm[s[0]:s[1]])
            if gap < MERGE_GAP and pm is not None and smed is not None and abs(pm - smed) <= MERGE_C:
                p[1] = s[1]
                changed = True
            else:
                out.append(s)
        segs = out
    return segs


def segment_v2(f0, kept, fps=FPS):
    """Returns (notes (N,3) start_s,pitch_hz,dur_s, vibrato_p2p_cents (N,), onset_idx, offset_idx)."""
    f0 = np.asarray(f0, np.float32)
    kept = np.asarray(kept, bool) & (f0 > 0)
    T = len(f0)
    if T == 0 or not kept.any():
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), [], []

    raw = np.full(T, np.nan)
    raw[kept] = 1200.0 * np.log2(f0[kept] / 55.0)
    sm = smooth_cents(raw)

    segs = []
    t = 0
    while t < T:
        if not kept[t]:
            t += 1
            continue
        run_start = t
        while t < T and kept[t]:
            t += 1
        run_end = t
        pos = run_start
        while pos < run_end:
            cut = None
            marked = 0
            for i in range(pos + 1, run_end):
                ref = _med(sm[pos:i])
                dev = abs(sm[i] - ref) if (ref is not None and np.isfinite(sm[i])) else 0.0
                if dev >= STEP_C:
                    marked += 1
                    if marked >= STEP_HOLD:
                        cut = i - STEP_HOLD + 1
                        break
                else:
                    marked = 0
            if cut is None or cut <= pos:
                segs.append([pos, run_end])
                break
            segs.append([pos, cut])
            pos = cut

    segs = merge_segs(segs, sm)

    notes, vib, ons, offs = [], [], [], []
    for s, e in segs:
        sel = kept[s:e]
        span = e - s
        n = int(sel.sum())
        if n < MIN_FRAMES or span < MIN_LEN:
            continue
        smv = sm[s:e][sel]
        med = _med(smv)
        if med is None:
            continue
        mad = float(np.median(np.abs(smv - med)))
        if mad > JITTER_C:            # gate on the SMOOTHED contour: wide vibrato survives
            continue
        rv = raw[s:e][sel]
        p5, p95 = np.percentile(rv, [5, 95])
        notes.append((s / fps, float(np.median(f0[s:e][sel])), span / fps))
        vib.append(float(p95 - p5))
        ons.append(int(s))
        offs.append(int(e - 1))
    if not notes:
        return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), [], []
    return (np.asarray(notes, np.float32), np.asarray(vib, np.float32), ons, offs)


def build_clips():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(SRC_STATS, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    log(f"labeller_v2: {len(rows)} v1c clips -> {OUT}")
    per_clip = {}
    out_rows = []
    n_skip = 0
    for r in rows:
        nm = r["name"]
        sp = os.path.join(SRC_CLIPS, nm + ".npz")
        if not os.path.exists(sp):
            log(f"  MISSING {nm}")
            n_skip += 1
            continue
        z = np.load(sp)
        f0 = np.asarray(z["f0"], np.float32)
        voiced = (np.asarray(z["voiced"]) > 0)
        T = len(f0)
        notes, vib, ons, offs = segment_v2(f0, voiced)
        if len(notes) == 0:
            log(f"  skip {nm}: no notes from segment_v2")
            n_skip += 1
            continue
        onset = np.zeros(T, np.uint8)
        offset = np.zeros(T, np.uint8)
        for i in ons:
            onset[min(i, T - 1)] = 1
        for i in offs:
            offset[min(i, T - 1)] = 1
        dst = os.path.join(OUT, nm + ".npz")
        if os.path.exists(dst):
            log(f"  exists, not overwritten: {nm}")
        else:
            np.savez_compressed(dst, mel=z["mel"], f0=f0, voiced=np.asarray(z["voiced"]),
                                onset=onset, offset=offset, notes=notes.astype(np.float32),
                                dur=z["dur"], sr=z["sr"], fps=z["fps"],
                                vibrato=vib.astype(np.float32), note_vib_source="p95-p5_cents")
        old = np.asarray(z["notes"], np.float32) if "notes" in z.files else np.zeros((0, 3))
        row = dict(r)
        row["notes_v1c"] = len(old)
        row["notes"] = len(notes)
        row["median_note_ms_v1c"] = round(float(np.median(old[:, 2])) * 1000, 1) if len(old) else 0.0
        row["median_note_ms"] = round(float(np.median(notes[:, 2])) * 1000, 1)
        row["median_vibrato_cents"] = round(float(np.median(vib)), 1) if len(vib) else 0.0
        out_rows.append(row)
        per_clip[nm] = {k: row[k] for k in ("src", "split", "notes_v1c", "notes",
                                            "median_note_ms_v1c", "median_note_ms",
                                            "median_vibrato_cents")}
        log(f"  {nm[:42]:42s} {r.get('src'):9s} {r.get('split'):8s} notes {len(old):4d} -> "
            f"{len(notes):3d}  med {row['median_note_ms_v1c']:6.1f} -> {row['median_note_ms']:6.1f} ms")
    if not out_rows:
        raise SystemExit("no clips built")
    fields = list(out_rows[0].keys())
    with open(os.path.join(PROJ, "data", "label_stats.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(PROJ, "data", "label_stats_v2.json"), "w", encoding="utf-8") as fh:
        json.dump({"params": {"median_win_frames": MED_WIN, "step_cents": STEP_C,
                              "step_hold_frames": STEP_HOLD, "merge_cents": MERGE_C,
                              "merge_gap_frames": MERGE_GAP, "min_len_frames": MIN_LEN,
                              "jitter_gate_cents_smoothed": JITTER_C},
                   "clips": per_clip}, fh, indent=1)
    log(f"done: {len(out_rows)} clips written, {n_skip} skipped")


if __name__ == "__main__":
    build_clips()
