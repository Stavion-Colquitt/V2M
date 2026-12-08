"""Score estimated note lists against references with mir_eval (run on py -3.14, which has mir_eval).

Usage:
  py -3.14 eval_notes.py --dir <folder> [--out score.json]
Folder holds matched pairs <name>_est.txt and <name>_ref.txt, one note per line:
  onset_seconds offset_seconds pitch_hz

Metrics (standard V2M evaluation, see Model Catalog.md):
  COn      onset only, onset tolerance 50 ms
  COnP     onset + pitch, 50 ms / 50 cents
  COnPOff  onset + pitch + offset, offset_ratio 0.2, min 50 ms
Reported as the mean over clips (macro F1).
"""
import argparse
import glob
import json
import os

import mir_eval
import numpy as np

ONSET_TOL = 0.05
PITCH_TOL = 50.0


def load(path):
    iv, pit = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 3:
                continue
            try:
                a, b, f = float(p[0]), float(p[1]), float(p[2])
            except ValueError:
                continue
            if b <= a or f <= 0:
                continue
            iv.append([a, b])
            pit.append(f)
    return np.array(iv, dtype=float).reshape(-1, 2), np.array(pit, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pairs = []
    for est in sorted(glob.glob(os.path.join(args.dir, "*_est.txt"))):
        ref = est.replace("_est.txt", "_ref.txt")
        if os.path.exists(ref):
            pairs.append((est, ref))
    if not pairs:
        raise SystemExit(f"no pairs in {args.dir}")

    acc = {k: [] for k in ("COn", "COnP", "COnPOff")}
    per_clip = {}
    for est_p, ref_p in pairs:
        name = os.path.basename(est_p).replace("_est.txt", "")
        rI, rP = load(ref_p)
        eI, eP = load(est_p)
        # mir_eval 0.8 returns one dict: COnPOff = Precision/Recall/F-measure,
        # COnP = *_no_offset, COn = Onset_*
        r = mir_eval.transcription.evaluate(
            rI, rP, eI, eP, onset_tolerance=ONSET_TOL, pitch_tolerance=PITCH_TOL,
            offset_ratio=0.2, offset_min_tolerance=0.05, strict=False)
        con = (r["Onset_Precision"], r["Onset_Recall"], r["Onset_F-measure"])
        conp = (r["Precision_no_offset"], r["Recall_no_offset"], r["F-measure_no_offset"])
        conpoff = (r["Precision"], r["Recall"], r["F-measure"])
        if conpoff is None:
            continue
        for key, val in (("COn", con), ("COnP", conp), ("COnPOff", conpoff)):
            acc[key].append(val)
        per_clip[name] = {"COn": con[2], "COnP": conp[2], "COnPOff": conpoff[2],
                          "ref_notes": int(len(rP)), "est_notes": int(len(eP))}

    out = {}
    for key, vals in acc.items():
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        out[key] = {"precision": float(arr[:, 0].mean()),
                    "recall": float(arr[:, 1].mean()),
                    "f1": float(arr[:, 2].mean()),
                    "n_clips": int(arr.shape[0])}
    out["per_clip"] = per_clip
    text = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print("COn %.4f  COnP %.4f  COnPOff %.4f  (%d clips)" % (
        out["COn"]["f1"], out["COnP"]["f1"], out["COnPOff"]["f1"], out["COn"]["n_clips"]))


if __name__ == "__main__":
    main()
