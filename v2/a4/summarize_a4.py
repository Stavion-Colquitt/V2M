"""Aggregate v2m a4 runs (arms A/B, seeds 1234-36) and compare with a3.

Run: py -3.12 summarize_a4.py
Writes summary.json next to this file (a4), reading a3\summary.json for the comparison.
"""
import glob
import json
import os
import statistics as st

PROJ = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(PROJ, "runs")
A3_SUMMARY = r"C:\Users\stavi\Projects\v2m\v2\a3\summary.json"
ARMS = ["A", "B"]
LABEL = {"A": "vocadito only", "B": "+moisesdb"}


def stats(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None, None
    return round(st.mean(vals), 4), round(st.stdev(vals), 4) if len(vals) > 1 else 0.0


def main():
    runs = []
    for p in sorted(glob.glob(os.path.join(RUNS, "*", "summary.json"))):
        with open(p, "r", encoding="utf-8") as fh:
            s = json.load(fh)
        name = s.get("run", os.path.basename(os.path.dirname(p)))
        s["arm"] = next((a for a in ARMS if f"_{a}_s" in name), "?")
        runs.append(s)

    arms = {}
    for a in ARMS:
        rs = [r for r in runs if r["arm"] == a]
        if not rs:
            continue
        arms[a] = {"arm": a, "label": LABEL[a], "seeds": [r.get("seed") for r in rs],
                   "n_runs": len(rs),
                   "mean_score": stats([r["best_score"] for r in rs])[0],
                   "std_score": stats([r["best_score"] for r in rs])[1],
                   "mean_COn": stats([r["best_COn"] for r in rs])[0],
                   "mean_COnP": stats([r["best_COnP"] for r in rs])[0],
                   "std_COnP": stats([r["best_COnP"] for r in rs])[1],
                   "mean_COnPOff": stats([r["best_COnPOff"] for r in rs])[0],
                   "std_COnPOff": stats([r["best_COnPOff"] for r in rs])[1],
                   "mean_best_epoch": stats([r["best_epoch"] for r in rs])[0],
                   "runs": rs}

    out = {"job": "v2m v2 attempt 4 (a4): labeller_v2 (200 ms median smoothing, 80 c / 60 ms "
                  "step rule, merge 50 c / 80 ms, min 100 ms, pitch = median raw f0)",
           "eval": "mir_eval, onset 50 ms, pitch 50 cents, offset_ratio 0.2",
           "selection": "best mean(COnP, COnPOff) on human A1 dev",
           "patience": 15, "epoch_cap": 120, "device": "RTX 4060 (GPU 0)", "arms": arms}

    if os.path.exists(A3_SUMMARY):
        with open(A3_SUMMARY, "r", encoding="utf-8") as fh:
            a3 = json.load(fh)
        out["a3_reference"] = {a: {k: a3["arms"][a].get(k) for k in
                                   ("mean_score", "std_score", "mean_COn", "mean_COnP",
                                    "std_COnP", "mean_COnPOff")}
                               for a in ARMS if a in a3.get("arms", {})}

    qp = os.path.join(PROJ, "labelcheck", "quality.json")
    if os.path.exists(qp):
        with open(qp, "r", encoding="utf-8") as fh:
            q = json.load(fh)
        out["label_quality"] = {k: q[k] for k in ("n", "scores", "notes_per_clip",
                                                  "median_note_ms", "held_tone_notes_per_clip")
                                if k in q}

    with open(os.path.join(PROJ, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    print("arm  label            mean(COnP,COnPOff)   COnP             COnPOff          best_epoch  n")
    for a in ARMS:
        if a in arms:
            d = arms[a]
            print(f"{a}    {d['label']:<16} {d['mean_score']:.4f} +- {d['std_score']:.4f}  "
                  f"{d['mean_COnP']:.4f} +- {d['std_COnP']:.4f}  "
                  f"{d['mean_COnPOff']:.4f} +- {d['std_COnPOff']:.4f}  {d['mean_best_epoch']:.1f}  {d['n_runs']}")
    if "a3_reference" in out:
        print("a3 ref:", json.dumps(out["a3_reference"]))


if __name__ == "__main__":
    main()
