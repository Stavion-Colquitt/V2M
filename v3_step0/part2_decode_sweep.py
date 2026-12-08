"""V3 STEP 0 / PART 2: decode post-processing sweep on the v1b best.pt. No training.

Post-processing applied to the model's own decoded notes (v1b decode_notes output):
    min note duration in {0, 60, 100, 150} ms  x  merge adjacent same-pitch notes
    (<= 50 cents) separated by gaps <= {0, 40, 80} ms   (merge first, then min-dur drop)

Dev accuracy: 10 vocadito dev clips, reference = HUMAN notesA1, scored through
v2\\a3\\train_v1c.py's decode/eval path (a3 module loaded by file, not edited).
Quality: 60 VocalSet long_tones from v1c\\measure (model run through
measure_vibrato.model_notes, i.e. the same mel front end and decoder).

Run: py -3.12 -u part2_decode_sweep.py
"""
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import importlib.util
import json
import sys
import time

import numpy as np
import torch

V1C = r"C:\Users\stavi\Projects\v2m\v1c"
V1B = r"C:\Users\stavi\Projects\v2m\v1b"
A3 = r"C:\Users\stavi\Projects\v2m\v2\a3"
OUT = r"C:\Users\stavi\Projects\v2m\v3_step0"
CKPT = os.path.join(V1B, "runs", "v2m_v1b", "ckpt", "best.pt")

sys.path.insert(0, V1C)
sys.path.insert(0, V1B)
sys.path.insert(0, os.path.join(V1C, "measure"))
import model_v2m            # v1c copy (same architecture as the ckpt)
import measure_vibrato as mv
import soundfile as sf


def load_a3():
    spec = importlib.util.spec_from_file_location("a3_train_v1c", os.path.join(A3, "train_v1c.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["a3_train_v1c"] = mod
    spec.loader.exec_module(mod)
    return mod


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def postprocess(notes, min_dur_ms, gap_ms):
    ns = sorted([[float(s), float(e), float(p)] for s, e, p in notes])
    if gap_ms > 0 and len(ns) > 1:
        merged = [ns[0][:]]
        for s, e, p in ns[1:]:
            ps, pe, pp = merged[-1]
            if pp > 0 and p > 0 and abs(1200.0 * np.log2(p / pp)) <= 50.0 and (s - pe) * 1000.0 <= gap_ms:
                merged[-1] = [ps, max(e, pe), pp]     # keep the first pitch, extend the span
                continue
            merged.append([s, e, p])
        ns = merged
    if min_dur_ms > 0:
        ns = [n for n in ns if (n[1] - n[0]) * 1000.0 >= min_dur_ms]
    return [tuple(n) for n in ns]


def quality(notes, voiced_s, dur_s):
    d = [e - s for s, e, p in notes]
    return {"n_notes": len(notes),
            "notes_per_s": len(notes) / dur_s if dur_s > 0 else None,
            "notes_per_s_voiced": len(notes) / voiced_s if voiced_s > 0.2 else None,
            "median_note_dur_s": float(np.median(d)) if d else None}


def main():
    os.makedirs(OUT, exist_ok=True)
    a3 = load_a3()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    assert "4060" in name, f"refusing to run on {name} (4060 only)"
    log(f"device: {name}")

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = model_v2m.V2MModel()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    log(f"ckpt {CKPT} epoch={ck.get('epoch')} step={ck.get('step')}")
    assert int(ck.get("epoch") or -1) == 44, f"unexpected epoch {ck.get('epoch')}"

    # ---------------- dev clips (vocadito, human notesA1 reference) ----------------
    import csv as _csv
    dev_names = []
    with open(os.path.join(a3.DATA, "label_stats.csv"), "r", encoding="utf-8") as fh:
        for r in _csv.DictReader(fh):
            if r["split"] == "dev":
                dev_names.append(r["name"])
    dev_clips = a3.load_clips(dev_names)
    a1 = a3.dev_ref_table(dev_clips, "A1")
    log(f"dev clips {len(dev_clips)}: {[c['name'] for c in dev_clips]}")
    missing = [c["name"] for c in dev_clips if c["name"] not in a1]
    if missing:
        raise SystemExit(f"missing human A1 for {missing}")

    raw_dev = {}
    with torch.no_grad():
        for c in dev_clips:
            mel = c["mel"].astype(np.float32)
            mu = mel.mean(axis=1, keepdims=True)
            sd = mel.std(axis=1, keepdims=True) + 1e-5
            x = torch.from_numpy((mel - mu) / sd)[None].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, v, on, off = model(x)
            p = p.float()[0].cpu().numpy()
            pv = torch.sigmoid(v.float())[0].cpu().numpy()
            po = torch.sigmoid(on.float())[0].cpu().numpy()
            bins_hz = a3.FMIN * (2.0 ** (p.argmax(-1) / a3.BINS_PER_OCT))
            est = a3.decode_notes(pv, po, bins_hz)
            raw_dev[c["name"]] = [[float(s), float(e), float(f)] for s, e, f in est]
            log(f"dev {c['name']}: raw notes {len(est)}")
    dur_dev = {c["name"]: c["mel"].shape[1] / float(a3.FPS) for c in dev_clips}

    # ---------------- 60 VocalSet long tones (quality numbers only) ----------------
    manifest, avail = mv.build_vocalset()
    lt = manifest["long_tones"]
    log(f"long_tones files: {len(lt)} (available {avail.get('long_tones')})")
    raw_lt = []
    t0 = time.time()
    for i, path in enumerate(lt):
        try:
            y, sr = sf.read(path, dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            y = y[:int(round(mv.MAX_SEC * sr))]
            if sr != mv.SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=mv.SR, res_type="soxr_hq")
            mel = mv.logmel(np.ascontiguousarray(y, dtype=np.float32))
            pv, bins_hz, est = mv.model_notes(model, device, mel)
            raw_lt.append({"file": os.path.basename(path), "dur_s": len(y) / mv.SR,
                           "voiced_s": float((np.asarray(pv) > 0.5).sum()) / mv.FPS,
                           "notes": [[float(s), float(e), float(p)] for s, e, p in est]})
        except Exception as e:
            log(f"long_tones FAIL {os.path.basename(path)}: {type(e).__name__}: {e}")
            raw_lt.append({"file": os.path.basename(path), "error": f"{type(e).__name__}: {e}"})
        if (i + 1) % 10 == 0:
            log(f"long_tones {i+1}/{len(lt)} {time.time()-t0:.0f}s")
    lt_ok = [r for r in raw_lt if "error" not in r]
    log(f"long_tones decoded: {len(lt_ok)}/{len(raw_lt)}")

    # ---------------- sweep ----------------
    grid = []
    for md in (0, 60, 100, 150):
        for gap in (0, 40, 80):
            grid.append((md, gap))
    results = []
    base_dir = os.path.join(OUT, "sweep")
    for md, gap in grid:
        tag = f"md{md}_gap{gap}"
        edir = os.path.join(base_dir, tag)
        os.makedirs(edir, exist_ok=True)
        dev_q = []
        for c in dev_clips:
            nm = c["name"]
            est = postprocess(raw_dev[nm], md, gap)
            a3.write_notes(os.path.join(edir, f"{nm}_est.txt"), est)
            a3.write_notes(os.path.join(edir, f"{nm}_ref.txt"), a1[nm])
            vf = (c["mel"].shape[1] and float(np.sum(c.get("voiced", np.array([1])) > 0.5))) if False else None
            q = quality(est, 0.0, dur_dev[nm])
            dev_q.append(q["n_notes"])
        sc = a3.run_eval(edir, os.path.join(edir, "score.json"))
        per_file, med_dur, nps, npsv = [], [], [], []
        for r in lt_ok:
            est = postprocess(r["notes"], md, gap)
            q = quality(est, r["voiced_s"], r["dur_s"])
            per_file.append(q["n_notes"])
            if q["median_note_dur_s"] is not None:
                med_dur.append(q["median_note_dur_s"])
            nps.append(q["notes_per_s"])
            npsv.append(q["notes_per_s_voiced"])
        row = {"min_dur_ms": md, "merge_gap_ms": gap,
               "COn": sc["COn"]["f1"] if sc else None,
               "COnP": sc["COnP"]["f1"] if sc else None,
               "COnPOff": sc["COnPOff"]["f1"] if sc else None,
               "dev_notes_per_file": float(np.mean(dev_q)),
               "lt_notes_per_file": float(np.mean(per_file)),
               "lt_notes_per_s": float(np.mean(nps)),
               "lt_notes_per_s_voiced": float(np.mean(npsv)),
               "lt_median_note_dur_s": float(np.median(med_dur))}
        results.append(row)
        log(f"{tag}: COn {row['COn']:.4f} COnP {row['COnP']:.4f} COnPOff {row['COnPOff']:.4f} "
            f"dev notes/file {row['dev_notes_per_file']:.1f} "
            f"lt notes/file {row['lt_notes_per_file']:.1f} nps {row['lt_notes_per_s']:.2f} "
            f"meddur {row['lt_median_note_dur_s']*1000:.0f}ms")

    out = {"ckpt": CKPT, "ckpt_epoch": ck.get("epoch"), "device": name,
           "dev_ref": "vocadito human notesA1", "dev_clips": [c["name"] for c in dev_clips],
           "long_tones_files": len(lt_ok), "long_tones_source": "v1c\\measure build_vocalset",
           "sweep": results,
           "raw_lt": raw_lt}
    with open(os.path.join(OUT, "results_part2_sweep.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log("wrote results_part2_sweep.json")


if __name__ == "__main__":
    main()
