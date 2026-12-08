"""V2M v1b: label-free measurement of extra vocals, vibrato vs straight.

Every number here is AGREEMENT with the two-tracker consensus
(labeller.track / labeller.segment) or a label-free sanity check.
None of it is accuracy against ground truth.
No training, no held-out evaluation sets, GPU = RTX 4060 only.

Model: v1b best.pt (best dev COnPOff 0.1028 at epoch 44), reused as-is through
model_v2m.V2MModel + train_v1b.decode_notes. Mel front end = labeller.py's
(16 kHz, n_fft 512, hop 160, 96 mels, 32..7600 Hz, log power), the same one the
model was trained on.

Run (from the v1c\measure folder):
    py -3.12 -u measure_vibrato.py
"""
import csv
import glob
import json
import os
import subprocess
import sys
import time

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import numpy as np

MEAS = r"C:\Users\stavi\Projects\v2m\v1c\measure"
V1B = r"C:\Users\stavi\Projects\v2m\v1b"
V1C = r"C:\Users\stavi\Projects\v2m\v1c"
VSET = r"C:\Users\stavi\Projects\datasets\daw-denoiser\vocalset"
OWN_JSON = os.path.join(V1C, "data", "own_sources.json")
EVAL_PY = os.path.join(V1C, "eval_notes.py")
PY314 = r"C:\Users\stavi\AppData\Local\Python\pythoncore-3.14-64\python.exe"
PY314_SITE = r"C:\Users\stavi\AppData\Roaming\Python\Python314\site-packages"

CKPTS = [
    (os.path.join(V1B, "runs", "v2m_v1b", "ckpt", "best.pt"), "v1b/runs/v2m_v1b"),
    (os.path.join(V1C, "runs", "v2m_v1b", "ckpt", "best.pt"), "v1c/runs/v2m_v1b"),
    (os.path.join(V1C, "runs", "v2m_v1c", "ckpt", "best.pt"), "v1c/runs/v2m_v1c (v1c, not used if v1b found)"),
]

sys.path.insert(0, V1C)
sys.path.insert(0, V1B)
import librosa
import soundfile as sf
import torch

import model_v2m
import train_v1b
import labeller

TOL = 30.0
SR = labeller.SR
FPS = labeller.FPS
FMIN_HZ = 65.0
TECH = ["fast_forte", "fast_piano", "vocal_fry", "lip_trill", "vibrato", "straight",
        "breathy", "belt", "forte", "piano"]
GROUPS = ["scales_vibrato", "scales_straight", "arpeggios_vibrato", "arpeggios_straight",
          "excerpts_vibrato", "excerpts_straight", "long_tones", "own_lead"]
PER_GROUP = 60
MAX_SEC = 20.0          # VocalSet excerpt per file
MAX_SEC_OWN = 60.0      # Stavion's lead vocals per file


def pick_ckpt():
    found = []
    for path, tag in CKPTS:
        if not os.path.exists(path):
            print(f"missing: {path}", flush=True)
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ck = torch.load(path, map_location="cpu")
        found.append((path, tag, ck))
        print(f"candidate {tag}: {path} epoch={ck.get('epoch')} best={ck.get('best')}", flush=True)
    if not found:
        raise SystemExit("no checkpoint found")
    for f in found:
        try:
            if int(f[2].get("epoch") or -1) == 44:
                return f[0], f[1], f[2]
        except Exception:
            pass
    return found[0][0], found[0][1], found[0][2]


def logmel(y):
    """Same front end as labeller.py / training data."""
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=labeller.NFFT, hop_length=labeller.HOP,
                                       n_mels=labeller.NMELS, fmin=32.0, fmax=7600.0,
                                       power=2.0, center=True)
    return np.log(np.maximum(m, 1e-5)).astype(np.float32)


@torch.no_grad()
def model_notes(model, device, mel):
    """Per-utterance normalisation + forward + v1b decode_notes, as in train_v1b.evaluate."""
    mu = mel.mean(axis=1, keepdims=True)
    sd = mel.std(axis=1, keepdims=True) + 1e-5
    x = torch.from_numpy((mel - mu) / sd)[None].to(device)
    if device.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, v, on, off = model(x)
    else:
        p, v, on, off = model(x)
    p = p.float()[0].cpu().numpy()
    pv = torch.sigmoid(v.float())[0].cpu().numpy()
    po = torch.sigmoid(on.float())[0].cpu().numpy()
    bins_hz = model_v2m.FMIN * (2.0 ** (p.argmax(-1) / model_v2m.BINS_PER_OCT))
    return pv, bins_hz, train_v1b.decode_notes(pv, po, bins_hz)


def _medfilt(x, size):
    try:
        from scipy.ndimage import median_filter
        return median_filter(x, size=size, mode="nearest")
    except Exception:
        k = size // 2
        p = np.pad(x, (k, k), mode="edge")
        w = np.lib.stride_tricks.sliding_window_view(p, size)
        return np.median(w, axis=1)


def vibrato_extent(f0, kept):
    """Peak-to-peak, in cents, of the consensus f0: 300 ms median detrend, 90th pct x2."""
    m = kept & (f0 > 0)
    if int(m.sum()) < 50:
        return None
    idx = np.where(m)[0]
    c = 1200.0 * np.log2(f0[m].astype(np.float64) / FMIN_HZ)
    full = np.interp(np.arange(len(f0)), idx, c)
    size = int(round(0.30 * FPS)) | 1
    dev = np.abs(full - _medfilt(full, size))[idx]
    return float(2.0 * np.percentile(dev, 90))


def parse_name(path):
    b = os.path.basename(path)
    st = b[:-4] if b.lower().endswith(".wav") else b
    toks = st.split("_")
    low = st.lower()
    singer = toks[0] if toks else "?"
    if "long_tones" in low:
        cat = "long_tones"
    elif "_arpeggios" in low:
        cat = "arpeggios"
    elif "_scales" in low:
        cat = "scales"
    elif "_excerpts" in low:
        cat = "excerpts"
    else:
        cat = "other"
    tech = "other"
    for t in TECH:
        if "_" + t in low:
            tech = t
            break
    return {"name": st, "singer": singer, "category": cat, "technique": tech}


def pick_spread(files, n):
    """Round-robin across singers so a group is not one voice."""
    by = {}
    for p in files:
        by.setdefault(parse_name(p)["singer"], []).append(p)
    for s in by:
        by[s].sort()
    singers = sorted(by)
    out = []
    while singers and len(out) < n and any(by[s] for s in singers):
        for s in singers:
            if by[s] and len(out) < n:
                out.append(by[s].pop(0))
    return out


def build_vocalset():
    groups = {g: [] for g in GROUPS}
    files = []
    for split in ("train", "dev", "test"):
        files.extend(sorted(glob.glob(os.path.join(VSET, split, "*.wav"))))
    for p in files:
        meta = parse_name(p)
        if meta["category"] == "long_tones":
            groups["long_tones"].append(p)
        elif meta["technique"] in ("vibrato", "straight"):
            g = f"{meta['category']}_{meta['technique']}"
            if g in groups:
                groups[g].append(p)
    picked = {}
    for g in GROUPS[:-1]:
        picked[g] = pick_spread(groups[g], PER_GROUP)
    return picked, {g: len(groups[g]) for g in GROUPS[:-1]}


def build_own():
    with open(OWN_JSON, "r", encoding="utf-8") as fh:
        items = json.load(fh)
    best = {}
    for it in items:
        p = it.get("path") or ""
        low = p.lower().replace("/", "\\")
        if "lead vocal" not in low or "_deleted" in low or not os.path.exists(p):
            continue
        parent = os.path.dirname(p)
        base = os.path.basename(parent).lower()
        song = os.path.dirname(parent) if base in ("stems", "derived", "extras") else parent
        pri = 0 if base == "stems" else 1 if base == "derived" else 2
        key = song.lower()
        if key not in best or pri < best[key][0]:
            best[key] = (pri, p)
    return [v[1] for k, v in sorted(best.items())]


def measure_file(model, device, path, group, max_sec):
    info = sf.info(path)
    frames = min(int(max_sec * info.samplerate), int(info.frames))
    y, sr = sf.read(path, frames=frames, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    if len(y) < SR:
        raise RuntimeError(f"only {len(y)/SR:.2f}s audio")
    mel = logmel(y)
    pv, bins_hz, est = model_notes(model, device, mel)
    f0, kept, tstats = labeller.track(y, TOL)
    cons, _ons, _offs = labeller.segment(f0, kept, TOL)
    T = int(min(len(f0), len(pv), mel.shape[1]))
    mv = pv[:T] > 0.5
    kv = np.asarray(kept[:T], bool)
    both = mv & kv
    if int(both.sum()) >= 5:
        cents = 1200.0 * np.abs(np.log2(bins_hz[:T][both] / f0[:T][both]))
        pct50 = float((cents <= 50).mean())
        pct100 = float((cents <= 100).mean())
        octave = float((np.abs(cents - 1200.0) <= 100.0).mean())
    else:
        pct50 = pct100 = octave = None
    voiced_s = float(kv.sum()) / FPS
    durs = [e - s for s, e, p in est]
    meta = parse_name(path) if group != "own_lead" else {"singer": "own", "category": "own",
                                                         "technique": "own"}
    r = {"group": group, "file": os.path.basename(path), "singer": meta["singer"],
         "category": meta["category"], "technique": meta["technique"],
         "dur_s": round(len(y) / SR, 2), "voiced_s": round(voiced_s, 2),
         "frame_agreement": float((mv == kv).mean()) if T else None,
         "model_voiced_frac": float(mv.mean()) if T else None,
         "cons_voiced_frac": float(kv.mean()) if T else None,
         "pct_50c": pct50, "pct_100c": pct100, "octave_err": octave,
         "est_notes": int(len(est)), "cons_notes": int(len(cons)),
         "notes_per_s_voiced": (len(est) / voiced_s) if voiced_s > 0.2 else None,
         "median_note_dur_s": float(np.median(durs)) if durs else None,
         "vibrato_extent_c": vibrato_extent(f0, kept),
         "tracker_disagree_cents": round(float(tstats.get("median_disagreement_cents", 0.0)), 1),
         "path": path}
    return r, est, cons


FIELDS = ["group", "file", "singer", "technique", "category", "dur_s", "voiced_s",
          "frame_agreement", "pct_50c", "pct_100c", "octave_err", "est_notes", "cons_notes",
          "notes_per_s_voiced", "median_note_dur_s", "vibrato_extent_c", "COn", "COnP",
          "COnPOff", "path", "error"]


def fmt(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def mean_of(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    return float(np.mean(v)) if v else None


def med_of(rs, k):
    v = [r[k] for r in rs if r.get(k) is not None]
    return float(np.median(v)) if v else None


def summarise(rows, group):
    rs = [r for r in rows if r.get("group") == group and "error" not in r]
    return {"files": len(rs),
            "frame_agreement": mean_of(rs, "frame_agreement"),
            "pct_50c": mean_of(rs, "pct_50c"),
            "pct_100c": mean_of(rs, "pct_100c"),
            "octave_err": mean_of(rs, "octave_err"),
            "notes_per_s_voiced": mean_of(rs, "notes_per_s_voiced"),
            "median_note_dur_s": med_of(rs, "median_note_dur_s"),
            "vibrato_extent_c_median": med_of(rs, "vibrato_extent_c"),
            "COn": mean_of(rs, "COn"), "COnP": mean_of(rs, "COnP"),
            "COnPOff": mean_of(rs, "COnPOff"),
            "voiced_s_mean": mean_of(rs, "voiced_s")}


def vib_split(rows, group=None, lo=40.0, hi=100.0):
    base = [r for r in rows if "error" not in r and r.get("vibrato_extent_c") is not None]
    if group:
        base = [r for r in base if r.get("group") == group]
    out = {}
    for tag, keep in (("extent_gt_100c", lambda e: e > hi), ("extent_lt_40c", lambda e: e < lo)):
        sub = [r for r in base if keep(r["vibrato_extent_c"])]
        out[tag] = {"files": len(sub),
                    "notes_per_s_voiced": mean_of(sub, "notes_per_s_voiced"),
                    "notes_per_file": mean_of(sub, "est_notes"),
                    "pct_50c": mean_of(sub, "pct_50c"),
                    "octave_err": mean_of(sub, "octave_err"),
                    "median_note_dur_s": med_of(sub, "median_note_dur_s")}
    return out


def run_f1(pairs):
    f1 = {}
    env = dict(os.environ)
    env["PYTHONPATH"] = PY314_SITE + os.pathsep + env.get("PYTHONPATH", "")
    for grp, pdir in pairs.items():
        if not glob.glob(os.path.join(pdir, "*_est.txt")):
            continue
        outj = os.path.join(MEAS, f"f1_{grp}.json")
        try:
            res = subprocess.run([PY314, EVAL_PY, "--dir", pdir, "--out", outj], env=env,
                                 capture_output=True, text=True, timeout=1800)
        except Exception as e:
            print(f"  F1 {grp} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        if res.returncode != 0 or not os.path.exists(outj):
            print(f"  F1 {grp} FAILED: {(res.stderr or res.stdout).strip()[:300]}", flush=True)
            continue
        with open(outj, "r", encoding="utf-8") as fh:
            f1[grp] = json.load(fh)
        print(f"  F1 {grp}: {res.stdout.strip()}", flush=True)
    return f1


def main():
    os.makedirs(MEAS, exist_ok=True)
    t_start = time.time()
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        nm = torch.cuda.get_device_name(0)
        assert "4060" in nm, f"refusing to run on {nm} (4060 only)"
        print(f"device: {nm}", flush=True)
    else:
        device = torch.device("cpu")
        print("device: CPU (CUDA not visible)", flush=True)

    ck_path, ck_tag, ck = pick_ckpt()
    model = model_v2m.V2MModel()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    print(f"using {ck_tag}: {ck_path} epoch={ck.get('epoch')}", flush=True)

    manifest, avail = build_vocalset()
    manifest["own_lead"] = build_own()
    print("available VocalSet files per group: " + json.dumps(avail), flush=True)
    print("own lead-vocal files: " + str(len(manifest["own_lead"])), flush=True)

    rows, pairs = [], {}
    for grp in GROUPS:
        files = manifest.get(grp, [])
        pdir = os.path.join(MEAS, "pairs", grp)
        os.makedirs(pdir, exist_ok=True)
        pairs[grp] = pdir
        t0 = time.time()
        nfail = 0
        for i, path in enumerate(files):
            try:
                r, est, cons = measure_file(model, device, path, grp,
                                            MAX_SEC_OWN if grp == "own_lead" else MAX_SEC)
                tag = f"{grp}__{i:03d}"
                train_v1b.write_notes(os.path.join(pdir, tag + "_est.txt"), est)
                train_v1b.write_notes(os.path.join(pdir, tag + "_ref.txt"),
                                      [(s, s + d, p) for s, p, d in cons])
                r["pair"] = tag
                rows.append(r)
                print(f"{grp} {i+1}/{len(files)} {os.path.basename(path)[:44]:44s} "
                      f"voiced {r['voiced_s']:5.1f}s f50 {fmt(r['pct_50c'])} "
                      f"notes {r['est_notes']:4d} vib {fmt(r['vibrato_extent_c'],0)} "
                      f"{time.time()-t0:.0f}s", flush=True)
            except Exception as e:
                nfail += 1
                print(f"{grp} FAIL {os.path.basename(path)}: {type(e).__name__}: {e}", flush=True)
                rows.append({"group": grp, "file": os.path.basename(path), "path": path,
                             "error": f"{type(e).__name__}: {e}"})
        print(f"== {grp}: {len(files)-nfail}/{len(files)} ok in {(time.time()-t0)/60:.1f} min",
              flush=True)

    f1 = run_f1(pairs)
    for r in rows:
        if r.get("pair") and r.get("group") in f1:
            pc = f1[r["group"]].get("per_clip", {}).get(r["pair"])
            if pc:
                r["COn"], r["COnP"], r["COnPOff"] = pc["COn"], pc["COnP"], pc["COnPOff"]

    group_stats = {g: summarise(rows, g) for g in GROUPS}
    lt = [r for r in rows if r.get("group") == "long_tones" and "error" not in r]
    long_tones = {"files": len(lt), "notes_per_file_mean": mean_of(lt, "est_notes"),
                  "notes_per_file_median": med_of(lt, "est_notes"),
                  "pct_files_ge3_notes": (float(np.mean([r["est_notes"] >= 3 for r in lt]))
                                           if lt else None),
                  "by_technique": {}}
    for t in sorted({r["technique"] for r in lt}):
        sub = [r for r in lt if r["technique"] == t]
        long_tones["by_technique"][t] = {
            "files": len(sub), "notes_mean": mean_of(sub, "est_notes"),
            "pct_ge3": float(np.mean([r["est_notes"] >= 3 for r in sub]))}
    key = {}
    for a, b in (("scales_vibrato", "scales_straight"),
                 ("arpeggios_vibrato", "arpeggios_straight"),
                 ("excerpts_vibrato", "excerpts_straight")):
        key[f"{a}_vs_{b}"] = {
            "vibrato": {k: group_stats[a][k] for k in
                        ("notes_per_s_voiced", "pct_50c", "median_note_dur_s", "octave_err")},
            "straight": {k: group_stats[b][k] for k in
                         ("notes_per_s_voiced", "pct_50c", "median_note_dur_s", "octave_err")}}
    key["pooled_extent_split"] = vib_split(rows)
    key["long_tones_extent_split"] = vib_split(rows, "long_tones")
    failed = [{"group": r["group"], "file": r["file"], "error": r["error"]}
              for r in rows if r.get("error")]
    result = {"timestamp": time.strftime("%Y-%m-%d %H:%M"),
              "checkpoint": {"tag": ck_tag, "path": ck_path, "epoch": ck.get("epoch"),
                             "best_dev_conpoff": ck.get("best")},
              "device": str(device), "tol_cents": TOL, "max_sec": MAX_SEC,
              "max_sec_own": MAX_SEC_OWN,
              "note": "Agreement with the two-tracker consensus and label-free sanity checks. Not accuracy.",
              "available_files": avail, "groups": group_stats, "long_tones": long_tones,
              "vibrato_compare": key, "failed": failed, "files": rows,
              "runtime_min": round((time.time() - t_start) / 60.0, 1)}
    with open(os.path.join(MEAS, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    with open(os.path.join(MEAS, "results.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md = []
    md.append("# V2M v1b on extra vocals: vibrato vs straight (label-free)")
    md.append("")
    md.append(f"- Run {result['timestamp']}, {result['runtime_min']} min on {result['device']}.")
    md.append(f"- Model: {ck_tag} `{ck_path}`, epoch {ck.get('epoch')}, "
              f"best dev COnPOff {ck.get('best')} (v1b, not v1c).")
    md.append("- Every number is AGREEMENT with the two-tracker consensus (librosa pyin + yin, "
              "30 cents, `v1c/labeller.py`) or a label-free sanity check. No ground truth is used, "
              "so these are not accuracy figures.")
    md.append(f"- VocalSet: first {MAX_SEC:.0f} s per file, up to {PER_GROUP} files per group, "
              "round-robin across singers. Own: first " + f"{MAX_SEC_OWN:.0f} s per song.")
    md.append("")
    md.append("## Per group")
    md.append("")
    md.append("| group | files | voiced-s | frame agree | %<=50c | %<=100c | octave err | "
              "notes/s voiced | med note dur s | COn | COnP | COnPOff | vib extent c (med) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        s = group_stats[g]
        md.append(f"| {g} | {s['files']} | {fmt(s['voiced_s_mean'],1)} | "
                  f"{fmt(s['frame_agreement'])} | {fmt(s['pct_50c'])} | {fmt(s['pct_100c'])} | "
                  f"{fmt(s['octave_err'])} | {fmt(s['notes_per_s_voiced'],2)} | "
                  f"{fmt(s['median_note_dur_s'],2)} | {fmt(s['COn'])} | {fmt(s['COnP'])} | "
                  f"{fmt(s['COnPOff'])} | {fmt(s['vibrato_extent_c_median'],0)} |")
    md.append("")
    md.append("F1 columns are model notes versus `labeller.segment()` pseudo-notes (agreement, "
              "macro mean over files, mir_eval COn 50 ms / COnP 50 c / COnPOff offset_ratio 0.2).")
    md.append("")
    md.append("## long_tones: notes per file (a steady held note should be about 1)")
    md.append("")
    md.append(f"- files {long_tones['files']}, notes/file mean "
              f"{fmt(long_tones['notes_per_file_mean'],2)}, median "
              f"{fmt(long_tones['notes_per_file_median'],1)}, "
              f"{fmt((long_tones['pct_files_ge3_notes'] or 0)*100,1)}% of files with >=3 notes "
              "(over-splitting).")
    md.append("")
    md.append("| technique | files | notes/file mean | % files >=3 notes |")
    md.append("|---|---|---|---|")
    for t, d in long_tones["by_technique"].items():
        md.append(f"| {t} | {d['files']} | {fmt(d['notes_mean'],2)} | {fmt(d['pct_ge3']*100,1)} |")
    md.append("")
    md.append("## Key comparison: vibrato vs straight")
    md.append("")
    for a, b in (("scales_vibrato", "scales_straight"),
                 ("arpeggios_vibrato", "arpeggios_straight"),
                 ("excerpts_vibrato", "excerpts_straight")):
        va, vb = group_stats[a], group_stats[b]
        md.append(f"- {a} vs {b}: notes/s voiced {fmt(va['notes_per_s_voiced'],2)} vs "
                  f"{fmt(vb['notes_per_s_voiced'],2)}; %<=50c {fmt(va['pct_50c'])} vs "
                  f"{fmt(vb['pct_50c'])}; median note {fmt(va['median_note_dur_s'],2)} s vs "
                  f"{fmt(vb['median_note_dur_s'],2)} s.")
    ps = key["pooled_extent_split"]
    md.append(f"- Pooled, consensus vibrato extent >100 c ({ps['extent_gt_100c']['files']} files): "
              f"{fmt(ps['extent_gt_100c']['notes_per_s_voiced'],2)} notes/s voiced, "
              f"%<=50c {fmt(ps['extent_gt_100c']['pct_50c'])}; extent <40 c "
              f"({ps['extent_lt_40c']['files']} files): "
              f"{fmt(ps['extent_lt_40c']['notes_per_s_voiced'],2)} notes/s voiced, "
              f"%<=50c {fmt(ps['extent_lt_40c']['pct_50c'])}.")
    ls = key["long_tones_extent_split"]
    md.append(f"- long_tones only, extent >100 c: "
              f"{fmt(ls['extent_gt_100c']['notes_per_file'],2)} notes/file; extent <40 c: "
              f"{fmt(ls['extent_lt_40c']['notes_per_file'],2)} notes/file.")
    if failed:
        md.append("")
        md.append(f"## Failed files ({len(failed)})")
        md.append("")
        for f_ in failed:
            md.append(f"- {f_['group']}/{f_['file']}: {f_['error']}")
    with open(os.path.join(MEAS, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"DONE in {(time.time()-t_start)/60:.1f} min, {len(rows)} rows, {len(failed)} failures",
          flush=True)
    print(json.dumps({g: {k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in group_stats[g].items()} for g in GROUPS}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
