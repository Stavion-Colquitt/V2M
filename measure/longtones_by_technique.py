"""long_tones follow-up: the main run's long_tones sample came out forte-only
(forte files sort first inside each singer), so sample every technique here.

Read-only on audio, same model / decode / tracker as measure_vibrato.py.
Writes long_tones_by_technique.json / .md into the measure folder.
Run: py -3.12 -u longtones_by_technique.py
"""
import glob
import json
import os
import sys
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

sys.path.insert(0, r"C:\Users\stavi\Projects\v2m\v1c\measure")
import numpy as np
import torch

import measure_vibrato as M

PER_TECH = 12
MEAS = M.MEAS


def build():
    files = []
    for split in ("train", "dev", "test"):
        files += sorted(glob.glob(os.path.join(M.VSET, split, "*.wav")))
    lt = [p for p in files if "long_tones" in os.path.basename(p).lower()]
    by = {}
    for p in lt:
        by.setdefault(M.parse_name(p)["technique"], []).append(p)
    picked, counts = [], {}
    for t in sorted(by):
        s = M.pick_spread(by[t], PER_TECH)
        counts[t] = len(by[t])
        picked += s
    return picked, counts


def main():
    t0 = time.time()
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        nm = torch.cuda.get_device_name(0)
        assert "4060" in nm, f"refusing to run on {nm}"
    else:
        device = torch.device("cpu")
    print(f"device: {device}", flush=True)
    path, tag, ck = M.pick_ckpt()
    model = M.model_v2m.V2MModel()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    picked, avail = build()
    print("available long_tones per technique: " + json.dumps(avail), flush=True)
    print(f"picked {len(picked)}", flush=True)
    pdir = os.path.join(MEAS, "pairs", "long_tones_strat")
    os.makedirs(pdir, exist_ok=True)
    rows = []
    for i, p in enumerate(picked):
        try:
            r, est, cons = M.measure_file(model, device, p, "long_tones", M.MAX_SEC)
            tagi = f"long_tones_strat__{i:03d}"
            M.train_v1b.write_notes(os.path.join(pdir, tagi + "_est.txt"), est)
            M.train_v1b.write_notes(os.path.join(pdir, tagi + "_ref.txt"),
                                    [(s, s + d, q) for s, q, d in cons])
            r["pair"] = tagi
            rows.append(r)
            print(f"{i+1}/{len(picked)} {os.path.basename(p)[:52]:52s} notes {r['est_notes']:3d} "
                  f"f50 {M.fmt(r['pct_50c'])} {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"FAIL {os.path.basename(p)}: {type(e).__name__}: {e}", flush=True)
    f1 = M.run_f1({"long_tones_strat": pdir})
    for r in rows:
        pc = f1.get("long_tones_strat", {}).get("per_clip", {}).get(r.get("pair"))
        if pc:
            r["COn"], r["COnP"], r["COnPOff"] = pc["COn"], pc["COnP"], pc["COnPOff"]
    out = {"checkpoint": {"tag": tag, "path": path, "epoch": ck.get("epoch")},
           "note": "Agreement with the two-tracker consensus, not accuracy.",
           "available": avail, "by_technique": {}, "files": rows}
    techs = sorted({r["technique"] for r in rows})
    for t in techs:
        sub = [r for r in rows if r["technique"] == t]
        out["by_technique"][t] = {
            "files": len(sub),
            "notes_per_file_mean": M.mean_of(sub, "est_notes"),
            "notes_per_file_median": M.med_of(sub, "est_notes"),
            "pct_files_ge3": float(np.mean([r["est_notes"] >= 3 for r in sub])),
            "notes_per_s_voiced": M.mean_of(sub, "notes_per_s_voiced"),
            "pct_50c": M.mean_of(sub, "pct_50c"),
            "vibrato_extent_c_median": M.med_of(sub, "vibrato_extent_c"),
            "COnPOff": M.mean_of(sub, "COnPOff")}
    with open(os.path.join(MEAS, "long_tones_by_technique.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    md = ["# long_tones, stratified across techniques (follow-up to measure_vibrato.py)", "",
          f"- {len(rows)} files, up to {PER_TECH} per technique, round-robin across singers, "
          "first 20 s each.", "- Agreement with the two-tracker consensus, not accuracy.", "",
          "| technique | files | notes/file mean | notes/file median | % files >=3 notes | "
          "notes/s voiced | %<=50c | vib extent c | COnPOff |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t, d in out["by_technique"].items():
        md.append(f"| {t} | {d['files']} | {M.fmt(d['notes_per_file_mean'],2)} | "
                  f"{M.fmt(d['notes_per_file_median'],1)} | {M.fmt(d['pct_files_ge3']*100,1)} | "
                  f"{M.fmt(d['notes_per_s_voiced'],2)} | {M.fmt(d['pct_50c'])} | "
                  f"{M.fmt(d['vibrato_extent_c_median'],0)} | {M.fmt(d['COnPOff'])} |")
    with open(os.path.join(MEAS, "long_tones_by_technique.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("DONE " + json.dumps({t: {k: (round(v, 3) if isinstance(v, float) else v)
                                    for k, v in d.items()}
                                for t, d in out["by_technique"].items()}), flush=True)


if __name__ == "__main__":
    main()
