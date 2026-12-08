"""V2M v1c labeller: two independent pitch trackers -> agreed frame labels -> note segments.

Trackers: librosa.pyin (probabilistic YIN + HMM voicing) and librosa.yin (frame-wise YIN),
both at 20 ms hop (50 fps) and interpolated to the 100 fps frame grid the model uses.
A frame is KEPT only if both trackers are voiced and their f0 agree within --tol cents.
Notes are segmented from the kept mask, low-confidence notes are discarded.

Human label confirmation: where note labels exist (vocadito notesA1, any MIDI next to a vocal
file), each human note is matched against the tracker pitch inside its span and the match rate
is reported at 20 / 30 / 50 cents.

Writes only under v2m\v1c\data. Read-only on the audio.
Run: py -3.12 -u labeller.py [--budget-src medleyvox,moisesdb] [--tol 30]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import librosa
import numpy as np
import soundfile as sf

PROJ = r"C:\Users\stavi\Projects\v2m\v1c"
OUT = os.path.join(PROJ, "data", "clips")
SR, HOP, NFFT, NMELS, FPS = 16000, 160, 512, 96, 100
THOP = 320                      # tracker hop: 20 ms -> 50 fps, interpolated to 100 fps
FMIN, FMAX = 65.0, 1100.0
MIN_NOTE_FRAMES = 6             # 60 ms
MIN_NOTE_PITCH_CENTS = 60.0     # median-abs-deviation gate on a note's own frames

SOURCES = {
    "vocadito": {
        "license": "CC BY 4.0", "license_url": "https://zenodo.org/records/5578807",
        "isolated": True, "human_labels": "notesA1 CSV per track", "commercial_safe": True},
    "moisesdb": {
        "license": "CC BY-NC-SA 4.0", "license_url": "https://music.ai/research/",
        "isolated": True, "human_labels": "none (per-stem, no notes)", "commercial_safe": False},
    "own": {
        "license": "Stavion's own recordings (approved for training by Stavion 2026-12-08)",
        "license_url": "", "isolated": True, "human_labels": "partly (DAW sessions)", "commercial_safe": True},
    "medleyvox": {
        "license": "UNVERIFIED (dataset paper release, terms not stated on disk)", "license_url": "",
        "isolated": True, "human_labels": "none", "commercial_safe": False},
    "cambridge-mt": {
        "license": "educational use terms (NOT used by default)", "license_url": "",
        "isolated": False, "human_labels": "none", "commercial_safe": False},
}


def log(msg, path):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def build_manifest(args):
    """Globs the vocal sources and applies per-source second budgets."""
    items = []
    # vocadito: 40 clips, ~20 s each; ids % 4 == 0 are the dev split -> eval only
    for p in sorted(glob.glob(os.path.join(r"D:\Datasets\vocadito\Audio", "vocadito_*.wav"))):
        tid = int(os.path.basename(p).split("_")[1].split(".")[0])
        items.append({"src": "vocadito", "path": p, "split": "dev" if tid % 4 == 0 else "train",
                      "labels": "human", "name": f"vocadito_{tid}"})
    # moisesdb: <uuid>/vocals/**/*.wav
    mb = []
    root = r"D:\Datasets\moisesdb\moisesdb\moisesdb_v0.1"
    if os.path.isdir(root):
        for d in sorted(os.listdir(root)):
            vd = os.path.join(root, d, "vocals")
            if os.path.isdir(vd):
                for p in sorted(glob.glob(os.path.join(vd, "**", "*.wav"), recursive=True)):
                    try:
                        info = sf.info(p)
                        if info.frames / info.samplerate < 10:
                            continue
                    except Exception:
                        continue
                    mb.append({"src": "moisesdb", "path": p, "split": "train",
                               "labels": "pseudo", "name": "moisesdb_" + d[:8] + "_" + os.path.basename(p)[:20]})
    items.extend(mb)
    if args.medleyvox:
        mv = []
        for p in sorted(glob.glob(os.path.join(r"D:\Datasets\medleyvox", "MedleyVox", "**", "gt", "**", "*.wav"),
                                recursive=True)):
            mv.append({"src": "medleyvox", "path": p, "split": "train", "labels": "pseudo",
                       "name": "medleyvox_" + hashlib.md5(p.encode()).hexdigest()[:8]})
        items.extend(mv)
    if args.own_list and os.path.exists(args.own_list):
        with open(args.own_list, "r", encoding="utf-8") as fh:
            own_files = json.load(fh)
        seen_base = set()
        for it in own_files:
            p = it["path"] if isinstance(it, dict) else it
            pl = p.lower()
            if "_deleted" in pl or "\\extras\\" in pl or "_old_" in pl:
                continue                     # duplicates of the same takes
            base = os.path.basename(pl)
            if base in seen_base:
                continue
            seen_base.add(base)
            if not os.path.exists(p):
                continue
            items.append({"src": "own", "path": p, "split": "train",
                          "labels": "midi" if isinstance(it, dict) and it.get("midi") else "pseudo",
                          "midi": it.get("midi") if isinstance(it, dict) else None,
                          "name": "own_" + hashlib.md5(p.encode()).hexdigest()[:8]})
    elif args.own:
        own = []
        for pat in args.own:
            for p in sorted(glob.glob(pat, recursive=True))[:400]:
                lp = p.lower()
                if not lp.endswith((".wav", ".flac")):
                    continue
                if not any(k in lp for k in ("vocal", "vox", "lead", "bgv", "bkv", "acapella")):
                    continue
                own.append({"src": "own", "path": p, "split": "train", "labels": "pseudo",
                            "name": "own_" + hashlib.md5(p.encode()).hexdigest()[:8]})
        items.extend(own)
    for it in items:
        try:
            i = sf.info(it["path"])
            it["dur"] = float(i.frames) / float(i.samplerate)
        except Exception:
            it["dur"] = 0.0
    items = [i for i in items if i["dur"] >= 5.0]
    # budgets: vocadito always full; moisesdb and own capped, medleyvox capped
    budget = {"moisesdb": args.budget_moisesdb * 3600.0, "own": args.budget_own * 3600.0,
              "medleyvox": args.budget_medleyvox * 3600.0}
    kept, used = [], {}
    for it in items:
        b = budget.get(it["src"], 1e9)
        if it["src"] == "vocadito":
            kept.append(it)
            continue
        if used.get(it["src"], 0.0) + it["dur"] <= b:
            kept.append(it)
            used[it["src"]] = used.get(it["src"], 0.0) + it["dur"]
    for it in kept:
        it["max_sec"] = 0 if it["src"] == "vocadito" else args.excerpt
    # hold out every 5th pseudo clip so the pseudo score is never on training data
    n = 0
    for it in kept:
        if it["src"] in ("moisesdb", "own", "medleyvox"):
            n += 1
            if n % 5 == 0:
                it["split"] = "pseudo_dev"
    return kept


def track(y, tol):
    """Two-tracker agreement on the 100 fps grid. Returns f0, kept mask, agreement stats."""
    f0a, va, _ = librosa.pyin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=2048,
                              hop_length=THOP, fill_na=0.0)
    f0b = librosa.yin(y, fmin=FMIN, fmax=FMAX, sr=SR, frame_length=2048, hop_length=THOP)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=THOP)[0]
    if len(rms) < 5:
        rms = np.pad(rms, (0, 5 - len(rms)))
    thr = max(10 ** (-50 / 20.0), float(np.percentile(rms, 90)) * 0.03)
    vb = (rms > thr) & np.isfinite(f0b) & (f0b > FMIN) & (f0b < FMAX)
    n = min(len(f0a), len(f0b), len(vb))
    f0a, f0b, va, vb = f0a[:n], f0b[:n], np.asarray(va[:n], bool), vb[:n]
    cents = np.zeros(n)
    both = va & vb & (f0a > 0) & (f0b > 0)
    cents[both] = 1200.0 * np.abs(np.log2(f0a[both] / f0b[both]))
    agree = both & (cents <= tol)
    # to 100 fps grid
    T = int(np.floor(len(y) / HOP))
    idx = np.minimum(n - 1, (np.arange(T) * HOP / THOP).round().astype(int))
    f0 = np.where(agree, np.sqrt(f0a * f0b), 0.0)[idx].astype(np.float32)   # geometric mean
    kept = agree[idx]
    stats = {"tracker_frames": int(n), "pyin_voiced": float(va.mean()) if n else 0.0,
             "yin_voiced": float(vb.mean()) if n else 0.0,
             "both_voiced": float(both.mean()) if n else 0.0,
             "agreed_frac_of_frames": float(kept.mean()) if len(kept) else 0.0,
             "median_disagreement_cents": float(np.median(cents[both])) if both.any() else 0.0}
    return f0, kept, stats


def segment(f0, kept, tol):
    """Kept mask -> notes. Onset: voicing start, pitch jump > 50 c, or energy-free pitch reset.
    Offset: voicing loss or pitch jump. Discards notes shorter than 60 ms or jittery ones."""
    notes, onsets, offsets = [], [], []
    T = len(f0)
    i = 0
    while i < T:
        if not kept[i]:
            i += 1
            continue
        j = i + 1
        while j < T and kept[j]:
            jump = 1200.0 * abs(np.log2(f0[j] / f0[j - 1]))
            if jump > 50.0:
                break
            j += 1
        if j - i >= MIN_NOTE_FRAMES:
            seg = f0[i:j]
            med = float(np.median(seg))
            dev = 1200.0 * np.abs(np.log2(seg / med))
            if float(np.median(dev)) <= MIN_NOTE_PITCH_CENTS and (dev <= tol * 3).mean() > 0.8:
                notes.append((i / FPS, med, (j - i) / FPS))
                onsets.append(i)
                offsets.append(j - 1)
        i = j
    return notes, onsets, offsets


def confirm_human(path, f0, kept, notes_csv, tol):
    """Human note labels vs tracker pitch. Returns per-tolerance match rates."""
    try:
        rows = []
        with open(notes_csv, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                p = line.replace(";", ",").replace("\t", ",").split(",")
                try:
                    rows.append([float(x) for x in p if x.strip() != ""])
                except ValueError:
                    continue
        rows = [r for r in rows if len(r) >= 3]
    except Exception:
        return None
    if not rows:
        return None
    res = {20: 0, 30: 0, 50: 0}
    n = 0
    for r in rows:
        s, pitch, dur = r[0], r[1], r[2]
        if pitch <= 0 or dur <= 0:
            continue
        i0 = max(0, int(s * FPS))
        i1 = min(len(f0), int((s + dur) * FPS))
        if i1 <= i0:
            continue
        sel = kept[i0:i1]
        if sel.sum() < 3:
            continue
        n += 1
        med = float(np.median(f0[i0:i1][sel]))
        c = 1200.0 * abs(np.log2(pitch / med))
        for t in res:
            if c <= t:
                res[t] += 1
    if n == 0:
        return {"notes": 0}
    return {"notes": n, **{f"match_{t}c": round(res[t] / n, 3) for t in res}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=30.0, help="tracker agreement tolerance, cents")
    ap.add_argument("--excerpt", type=int, default=150, help="max seconds kept per long track")
    ap.add_argument("--budget-moisesdb", type=float, default=2.5, help="hours")
    ap.add_argument("--budget-own", type=float, default=1.5, help="hours")
    ap.add_argument("--budget-medleyvox", type=float, default=0.0, help="hours (0 = excluded)")
    ap.add_argument("--medleyvox", action="store_true", help="include MedleyVox (license unverified)")
    ap.add_argument("--own-list", default=None, help="JSON list of vocal files from own_sources.py")
    ap.add_argument("--own", nargs="*", default=[r"D:\Ableton\Music\**\*.wav"],
                    help="glob patterns for Stavion's own vocal stems")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.budget_medleyvox <= 0:
        args.medleyvox = False

    os.makedirs(OUT, exist_ok=True)
    logp = os.path.join(PROJ, "logs", "labeller.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    manifest = build_manifest(args)
    if args.limit:
        manifest = manifest[:args.limit]
    tot = sum(i["dur"] for i in manifest)
    log(f"manifest: {len(manifest)} files, {tot/3600:.2f} h audio "
        f"(tol {args.tol} c, excerpt {args.excerpt}s)", logp)

    per_src = {}
    rows = []
    done = 0
    for it in manifest:
        try:
            y, sr = sf.read(it["path"], dtype="float32", always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            if it["max_sec"]:
                lim = it["max_sec"] * sr
                if len(y) > lim:
                    mid = (len(y) - lim) // 2
                    y = y[mid:mid + lim]
            if sr != SR:
                y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
            mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=NFFT, hop_length=HOP, n_mels=NMELS,
                                                 fmin=32.0, fmax=7600.0, power=2.0, center=True)
            logmel = np.log(np.maximum(mel, 1e-5)).astype(np.float16)
            T = logmel.shape[1]
            f0, kept, st = track(y, args.tol)
            n_f = min(T, len(f0), len(kept))
            f0 = np.asarray(f0[:n_f], np.float32)
            kept = np.asarray(kept[:n_f], bool)
            notes, ons, offs = segment(f0, kept, args.tol)
            voiced = np.zeros(T, np.uint8)
            voiced[:n_f] = kept
            f0p = np.zeros(T, np.float32)
            f0p[:n_f] = f0
            f0 = f0p
            onset = np.zeros(T, np.uint8)
            offset = np.zeros(T, np.uint8)
            for i in ons:
                onset[min(i, T - 1)] = 1
            for i in offs:
                offset[min(i, T - 1)] = 1
            if len(notes) == 0:
                log(f"  skip {it['name']}: no agreeing notes", logp)
                continue
            np.savez_compressed(os.path.join(OUT, it["name"] + ".npz"),
                                mel=logmel, f0=f0.astype(np.float32), voiced=voiced,
                                onset=onset, offset=offset,
                                notes=np.array(notes, np.float32),
                                dur=np.float32(len(y) / SR), sr=np.int32(SR), fps=np.int32(FPS))
            dur_s = len(y) / SR
            voiced_s = float(voiced.mean()) * dur_s
            row = {"name": it["name"], "src": it["src"], "split": it["split"], "path": it["path"],
                   "license": SOURCES[it["src"]]["license"], "labels": it["labels"],
                   "dur_s": round(dur_s, 1), "voiced_s": round(voiced_s, 1),
                   "notes": len(notes), "kept_frame_frac": round(float(voiced.mean()), 4),
                   "median_disagree_cents": round(st["median_disagreement_cents"], 1),
                   "pyin_voiced": round(st["pyin_voiced"], 3), "yin_voiced": round(st["yin_voiced"], 3)}
            rows.append(row)
            d = per_src.setdefault(it["src"], {"files": 0, "dur_s": 0.0, "voiced_s": 0.0, "notes": 0,
                                               "kept": [], "dis": []})
            d["files"] += 1
            d["dur_s"] += dur_s
            d["voiced_s"] += voiced_s
            d["notes"] += len(notes)
            d["kept"].append(float(voiced.mean()))
            d["dis"].append(st["median_disagreement_cents"])
            done += 1
            log(f"{done}/{len(manifest)} {it['name'][:44]:44s} {dur_s:6.1f}s voiced {100*voiced.mean():5.1f}% "
                f"notes {len(notes):4d} dis {st['median_disagreement_cents']:5.1f}c", logp)
        except Exception as e:
            log(f"  FAIL {it['name']}: {type(e).__name__}: {e}", logp)
            if os.environ.get("V2M_DEBUG"):
                import traceback
                log(traceback.format_exc()[-1600:], logp)

    # human-label confirmation on vocadito
    conf = {}
    for row in rows:
        if row["src"] == "vocadito" and row["labels"] == "human":
            tid = int(row["name"].split("_")[1])
            z = np.load(os.path.join(OUT, row["name"] + ".npz"))
            r = confirm_human(row["path"], z["f0"], z["voiced"] > 0,
                              os.path.join(r"D:\Datasets\vocadito\Annotations\Notes",
                                           f"vocadito_{tid}_notesA1.csv"), args.tol)
            if r:
                conf[row["name"]] = r
    with open(os.path.join(PROJ, "data", "confirm_vocadito.json"), "w", encoding="utf-8") as fh:
        json.dump(conf, fh, indent=1)

    summary = {}
    for k, d in per_src.items():
        tot_notes = sum(conf[n]["notes"] for n in conf) if k == "vocadito" and conf else None
        summary[k] = {"files": d["files"], "audio_h": round(d["dur_s"] / 3600, 3),
                      "voiced_h": round(d["voiced_s"] / 3600, 3),
                      "notes": d["notes"],
                      "kept_frame_frac_mean": round(float(np.mean(d["kept"])), 4) if d["kept"] else 0,
                      "median_disagree_cents": round(float(np.median(d["dis"])), 1) if d["dis"] else 0,
                      "license": SOURCES[k]["license"],
                      "commercial_safe": SOURCES[k]["commercial_safe"]}
    if conf:
        agg = {"20": 0.0, "30": 0.0, "50": 0.0}
        tot_n = 0
        for n, r in conf.items():
            if r.get("notes", 0) > 0:
                tot_n += r["notes"]
                for t in agg:
                    agg[t] += r[f"match_{t}c"] * r["notes"]
        summary["vocadito"]["human_match"] = {f"{t}c": round(agg[t] / max(1, tot_n), 3) for t in agg}
        summary["vocadito"]["human_notes_total"] = tot_n
    with open(os.path.join(PROJ, "data", "label_stats.json"), "w", encoding="utf-8") as fh:
        json.dump({"tol_cents": args.tol, "sources": summary, "clips": rows}, fh, indent=1)
    with open(os.path.join(PROJ, "data", "label_stats.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["name"])
        w.writeheader()
        w.writerows(rows)
    log(f"SUMMARY {json.dumps(summary)}", logp)


if __name__ == "__main__":
    main()
