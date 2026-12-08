"""V2M a4 label-quality check: OLD (v1c) vs NEW (a4) labeller notes against human notesA1.

For the 30 vocadito TRAIN clips and the 10 dev clips: write <name>_est.txt / <name>_ref.txt
pairs for mir_eval (py -3.14 eval_notes.py, 50 ms / 50 c / offset_ratio 0.2), plus note counts,
median note duration and the count on held-tone-like clips (human median note >= 350 ms).
Run: py -3.12 -u score_labels_v2.py
"""
import csv
import json
import os
import subprocess

import numpy as np

PROJ = r"C:\Users\stavi\Projects\v2m\v2\a4"
V1C = r"C:\Users\stavi\Projects\v2m\v1c"
OLD = os.path.join(V1C, "data", "clips")
NEW = os.path.join(PROJ, "data", "clips")
STATS = os.path.join(PROJ, "data", "label_stats.csv")
HUMAN = r"D:\Datasets\vocadito\Annotations\Notes"
CHK = os.path.join(PROJ, "labelcheck")
EVAL_PY = os.path.join(PROJ, "eval_notes.py")
PY314 = r"C:\Users\stavi\AppData\Local\Python\pythoncore-3.14-64\python.exe"
PY314_SITE = r"C:\Users\stavi\AppData\Roaming\Python\Python314\site-packages"


def human_notes(nm, annot="A1"):
    tid = str(nm).split("_")[-1]
    p = os.path.join(HUMAN, f"vocadito_{tid}_notes{annot}.csv")
    out = []
    if not os.path.exists(p):
        return out
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.replace(";", ",").replace("\t", ",").strip().split(",")
            if len(parts) < 3:
                continue
            try:
                s, f, d = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue
            if d > 0 and f > 0:
                out.append((s, s + d, f))
    out.sort()
    return out


def write_notes(path, notes):
    with open(path, "w", encoding="utf-8") as fh:
        for s, e, p in notes:
            fh.write(f"{s:.4f} {e:.4f} {p:.2f}\n")


def npz_notes(folder, nm):
    p = os.path.join(folder, nm + ".npz")
    if not os.path.exists(p):
        return []
    z = np.load(p)
    return [(float(a), float(a) + float(d), float(f)) for a, f, d in np.asarray(z["notes"], np.float32)]


def run_eval(d):
    outj = os.path.join(d, "score.json")
    env = dict(os.environ)
    env["PYTHONPATH"] = PY314_SITE + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([PY314, EVAL_PY, "--dir", d, "--out", outj], env=env,
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print("EVAL FAIL", d, (r.stderr or r.stdout)[-400:])
        return None
    with open(outj, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    with open(STATS, "r", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("src") == "vocadito"]
    if not rows:
        raise SystemExit("no vocadito rows in label_stats.csv")

    per_clip = {}
    dirs = {}
    for split in ("train", "dev", "all"):
        for which in ("old", "new"):
            d = os.path.join(CHK, f"{which}_{split}")
            os.makedirs(d, exist_ok=True)
            dirs[(which, split)] = d

    for r in rows:
        nm = r["name"]
        split = "dev" if r.get("split") == "dev" else "train"
        hn = human_notes(nm)
        if not hn:
            print("no human A1", nm)
            continue
        old = npz_notes(OLD, nm)
        new = npz_notes(NEW, nm)
        for which, notes in (("old", old), ("new", new)):
            for sp in (split, "all"):
                d = dirs[(which, sp)]
                write_notes(os.path.join(d, f"{nm}_est.txt"), notes)
                write_notes(os.path.join(d, f"{nm}_ref.txt"), hn)
        hdur = float(np.median([e - s for s, e, _ in hn]))
        per_clip[nm] = {"split": split,
                        "human_notes": len(hn), "old_notes": len(old), "new_notes": len(new),
                        "human_median_ms": round(hdur * 1000, 1),
                        "old_median_ms": round(float(np.median([e - s for s, e, _ in old])) * 1000, 1) if old else 0.0,
                        "new_median_ms": round(float(np.median([e - s for s, e, _ in new])) * 1000, 1) if new else 0.0,
                        "held_tone_like": bool(hdur >= 0.35)}

    scores = {}
    for (which, split), d in dirs.items():
        s = run_eval(d)
        if s is not None:
            scores[f"{which}_{split}"] = {k: round(s[k]["f1"], 4) for k in ("COn", "COnP", "COnPOff")}

    def agg(keys):
        return {f"{w}_mean_notes": round(float(np.mean([per_clip[k][f"{w}_notes"] for k in keys])), 2)
                for w in ("old", "new", "human")}

    tr = [k for k, v in per_clip.items() if v["split"] == "train"]
    dv = [k for k, v in per_clip.items() if v["split"] == "dev"]
    allk = list(per_clip)
    held = [k for k in allk if per_clip[k]["held_tone_like"]]

    def med(keys, f):
        vals = [per_clip[k][f] for k in keys if per_clip[k][f]]
        return round(float(np.median(vals)), 1) if vals else 0.0

    summary = {"n": {"train": len(tr), "dev": len(dv), "all": len(allk), "held": len(held)},
               "scores": scores,
               "notes_per_clip": {"train": agg(tr), "dev": agg(dv), "all": agg(allk)},
               "median_note_ms": {w: {"train": med(tr, f"{w}_median_ms"), "dev": med(dv, f"{w}_median_ms"),
                                      "all": med(allk, f"{w}_median_ms")} for w in ("old", "new", "human")},
               "held_tone_like_clips": held,
               "held_tone_notes_per_clip": {w: round(float(np.mean([per_clip[k][f"{w}_notes"] for k in held])), 2)
                                            for w in ("old", "new", "human")} if held else {},
               "per_clip": per_clip}
    with open(os.path.join(CHK, "quality.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)

    print("\n=== label quality: OLD (v1c) vs NEW (a4) vs human notesA1 ===")
    print(f"{'set':6s} {'labeller':9s} {'COn':>7s} {'COnP':>7s} {'COnPOff':>8s}")
    for split in ("train", "dev", "all"):
        for which in ("old", "new"):
            s = scores.get(f"{which}_{split}")
            if s:
                print(f"{split:6s} {which:9s} {s['COn']:7.4f} {s['COnP']:7.4f} {s['COnPOff']:8.4f}")
    print("\nnotes per clip  ", json.dumps(summary["notes_per_clip"]))
    print("median note ms  ", json.dumps(summary["median_note_ms"]))
    print("held-tone-like  ", json.dumps(summary["held_tone_notes_per_clip"]), "n=", len(held), held)
    print("per-clip (new / old / human):")
    for k in sorted(per_clip):
        c = per_clip[k]
        print(f"  {k:14s} {c['split']:5s} {c['new_notes']:4d} {c['old_notes']:4d} {c['human_notes']:4d}"
              f"  ms new {c['new_median_ms']:7.1f} old {c['old_median_ms']:7.1f} human {c['human_median_ms']:7.1f}"
              f"  held={c['held_tone_like']}")


if __name__ == "__main__":
    main()
