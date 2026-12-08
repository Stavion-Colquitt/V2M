"""Aggregate v2m a3 ablation runs: per-run numbers + mean/std over seeds per arm.

Run: py -3.12 summarize_a3.py
Reads  runs/<run>/summary.json  (written by train_v1c.py), sanity_v1b.json (human ceiling).
Writes summary.json next to this file.
"""
import glob
import json
import os
import statistics as st

PROJ = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(PROJ, "runs")
ARMS = ["A", "B", "C"]
LABEL = {"A": "vocadito only", "B": "+moisesdb", "C": "+own"}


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
        arm = next((a for a in ARMS if f"_{a}_s" in name or name.endswith(f"_{a}")), "?")
        s["arm"] = arm
        runs.append(s)

    arms = {}
    for a in ARMS:
        rs = [r for r in runs if r["arm"] == a]
        if not rs:
            continue
        m_score, sd_score = stats([r["best_score"] for r in rs])
        m_conp, sd_conp = stats([r["best_COnP"] for r in rs])
        m_conpoff, sd_conpoff = stats([r["best_COnPOff"] for r in rs])
        m_con, sd_con = stats([r["best_COn"] for r in rs])
        m_ep, sd_ep = stats([r["best_epoch"] for r in rs])
        m_a2, sd_a2 = stats([r.get("best_COnP_A2") for r in rs])
        m_a2o, sd_a2o = stats([r.get("best_COnPOff_A2") for r in rs])
        arms[a] = {"arm": a, "label": LABEL[a], "seeds": [r.get("seed") for r in rs],
                   "n_runs": len(rs),
                   "mean_score": m_score, "std_score": sd_score,
                   "mean_COn": m_con, "std_COn": sd_con,
                   "mean_COnP": m_conp, "std_COnP": sd_conp,
                   "mean_COnPOff": m_conpoff, "std_COnPOff": sd_conpoff,
                   "mean_best_epoch": m_ep, "std_best_epoch": sd_ep,
                   "mean_COnP_A2": m_a2, "std_COnP_A2": sd_a2,
                   "mean_COnPOff_A2": m_a2o, "std_COnPOff_A2": sd_a2o,
                   "runs": rs}

    out = {"job": "v2m v2 attempt 3 (a3): dev reference = human vocadito notesA1",
           "eval": "mir_eval, onset 50 ms, pitch 50 cents, offset_ratio 0.2",
           "selection": "best mean(COnP, COnPOff) on human A1 dev",
           "patience": 15, "epoch_cap": 120,
           "arms": arms}
    sp = os.path.join(PROJ, "sanity_v1b.json")
    if os.path.exists(sp):
        with open(sp, "r", encoding="utf-8") as fh:
            san = json.load(fh)
        out["sanity_v1b_best_pt"] = {k: san.get(k) for k in
                                     ("ckpt", "ckpt_epoch", "ckpt_step", "COn", "COnP", "COnPOff")}
        out["human_ceiling_A2_vs_A1"] = san.get("human_ceiling_A2_vs_A1")

    with open(os.path.join(PROJ, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)

    print("arm  label            mean(COnP,COnPOff)   COnP             COnPOff          best_epoch")
    for a in ARMS:
        if a not in arms:
            continue
        d = arms[a]
        print(f"{a}    {d['label']:<16} {d['mean_score']:.4f} +- {d['std_score']:.4f}  "
              f"{d['mean_COnP']:.4f} +- {d['std_COnP']:.4f}  "
              f"{d['mean_COnPOff']:.4f} +- {d['std_COnPOff']:.4f}  "
              f"{d['mean_best_epoch']:.1f}")
    print(json.dumps({k: out[k] for k in ("sanity_v1b_best_pt", "human_ceiling_A2_vs_A1") if k in out}))


if __name__ == "__main__":
    main()
