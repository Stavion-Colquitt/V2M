"""V2M v1 trainer: small causal CNN singing transcriber on vocadito (CC BY 4.0).

Smoke test : py -3.12 -u train_v2m.py --smoke
Real run   : py -3.12 -u train_v2m.py --epochs 400 --run-name v2m_v1
Resume     : py -3.12 -u train_v2m.py --epochs 400 --resolve-from latest (--resume)
Eval       : every epoch, mir_eval COn / COnP / COnPOff on the dev split (py -3.14 subprocess,
             eval_notes.py), macro F1 over the dev clips.

Lessons carried over from the STT run: per-utterance feature normalisation, bf16 autocast,
utf-8 stdout (detached cp1252 console), fixed-length crops so no padding waste, checkpoint
every epoch, peak-VRAM readout, and a short loss trace before the real run.

GPU 0 (RTX 4060) only: CUDA_VISIBLE_DEVICES is set before torch is imported and asserted.
"""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'          # MUST be before torch
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch

from model_v2m import V2MModel, count_params, FMIN, BINS_PER_OCT, NBINS
from augment_v1b import augment as augment_v1b   # v1b chain: reverb, EQ, bleed, codec, noise, masks

PROJ = r"C:\Users\stavi\Projects\v2m\v2\a4"        # v2 attempt 4: steadier (v2) labels
SRC_PROJ = r"C:\Users\stavi\Projects\v2m\v1c"      # data + clips are reused read-only from v1c
DATA = os.path.join(PROJ, "data")           # a4 clips + label_stats.csv (labeller_v2)
CLIPS = os.path.join(DATA, "clips")          # pseudo/human labelled npz from labeller.py
HUMAN_NOTES = r"D:\Datasets\vocadito\Annotations\Notes"   # vocadito_<id>_notesA1/A2.csv
LOGS = os.path.join(PROJ, "logs")
RUNS = os.path.join(PROJ, "runs")
LOG = os.path.join(LOGS, "train_a4.log")
EVAL_PY = os.path.join(PROJ, "eval_notes.py")
PY314 = r"C:\Users\stavi\AppData\Local\Python\pythoncore-3.14-64\python.exe"   # the interpreter that has mir_eval
PY314_SITE = r"C:\Users\stavi\AppData\Roaming\Python\Python314\site-packages"
FPS = 100


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=120)        # hard cap; early stopping decides
    p.add_argument("--patience", type=int, default=15)       # epochs on the dev score
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--win", type=int, default=400)          # 4 s of frames at 100 fps
    p.add_argument("--stride", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=0)         # unused, kept for parity with STT
    p.add_argument("--run-name", default="v2m_v2a4")
    p.add_argument("--sources", default="vocadito,moisesdb,own",
                   help="comma list from vocadito,moisesdb,own: which train clips to use")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dev-ref", default="human_a1", choices=["human_a1", "npz"],
                   help="dev reference: human vocadito notesA1 (default) or the npz notes (tracker)")
    p.add_argument("--sanity-ckpt", default=None,
                   help="score this checkpoint on the human dev reference and exit (no training)")
    return p.parse_args()


# ------------------------------------------------------------------ data
def load_clips(names):
    clips = []
    for nm in names:
        path = os.path.join(CLIPS, nm + ".npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        clips.append({
            "name": nm,
            "mel": z["mel"],                 # (96, T) float16
            "f0": z["f0"],                   # (T,)
            "voiced": z["voiced"],
            "onset": z["onset"],
            "offset": z["offset"],
            "notes": z["notes"],             # (N,3) start, pitch, dur
        })
    return clips


def load_human_notes(clip_name, annot="A1"):
    """Human vocadito note annotation -> [(onset_s, offset_s, pitch_hz), ...].

    Same source and parsing as v1\\data_prep.py: vocadito_<id>_notes<annot>.csv, no header,
    columns start_s, pitch_hz, dur_s (verified on disk, e.g. vocadito_4: 0.249614512,126.858,0.040634921).
    """
    tid = str(clip_name).split("_")[-1]
    path = os.path.join(HUMAN_NOTES, f"vocadito_{tid}_notes{annot}.csv")
    notes = []
    if not os.path.exists(path):
        return notes
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.replace(";", ",").replace("\t", ",").strip().split(",")
            if len(parts) < 3:
                continue
            try:
                s, f, d = float(parts[0]), float(parts[1]), float(parts[2])
            except ValueError:
                continue                       # header or stray text
            if d <= 0 or f <= 0:
                continue
            notes.append((s, s + d, f))
    notes.sort()
    return notes


def dev_ref_table(dev_clips, annot="A1"):
    """{clip name: human notes} for every dev clip that has that annotator's file."""
    table = {}
    for c in dev_clips:
        n = load_human_notes(c["name"], annot)
        if n:
            table[c["name"]] = n
    return table


def make_index(clips, win, stride):
    idx = []
    for ci, c in enumerate(clips):
        T = c["mel"].shape[1]
        if T <= win:
            idx.append((ci, 0))
        else:
            s = 0
            while s + win <= T:
                idx.append((ci, s))
                s += stride
    return idx


def augment(m, rng):
    g = rng.uniform(-6.0, 6.0) * 0.4                     # log-domain gain (approx dB/8.7)
    m += g
    if rng.random() < 0.5:                                # additive noise
        snr = rng.uniform(10.0, 30.0)
        m += rng.normal(0.0, 10 ** (-snr / 20.0), size=m.shape).astype(np.float32)
    for _ in range(2):                                    # freq masks
        if rng.random() < 0.5:
            w = rng.integers(1, 9)
            f0 = rng.integers(0, m.shape[0] - w)
            m[f0:f0 + w, :] = m.mean()
    for _ in range(2):                                    # time masks
        if m.shape[1] > 40 and rng.random() < 0.5:
            w = rng.integers(1, 21)
            t0 = rng.integers(0, m.shape[1] - w)
            m[:, t0:t0 + w] = m.mean()


def get_batch(clips, idxs, win, rng=None):
    B = len(idxs)
    mel = np.zeros((B, 96, win), np.float32)
    f0 = np.zeros((B, win), np.float32)
    voi = np.zeros((B, win), np.float32)
    on = np.zeros((B, win), np.float32)
    off = np.zeros((B, win), np.float32)
    for k, (ci, s) in enumerate(idxs):
        c = clips[ci]
        L = min(win, c["mel"].shape[1] - s)
        mel[k, :, :L] = c["mel"][:, s:s + L].astype(np.float32)
        f0[k, :L] = c["f0"][s:s + L]
        voi[k, :L] = c["voiced"][s:s + L]
        on[k, :L] = c["onset"][s:s + L]
        off[k, :L] = c["offset"][s:s + L]
        if rng is not None:
            augment_v1b(mel[k, :, :L], rng, clips, ci)
    mu = mel.mean(axis=2, keepdims=True)
    sd = mel.std(axis=2, keepdims=True) + 1e-5
    mel = (mel - mu) / sd
    bins = np.clip(np.round(BINS_PER_OCT * np.log2(np.maximum(f0, 1.0) / FMIN)), 0, NBINS - 1)
    return (torch.from_numpy(mel), torch.from_numpy(bins).long(), torch.from_numpy(voi),
            torch.from_numpy(on), torch.from_numpy(off))


# ------------------------------------------------------------------ decode + eval
def decode_notes(prob_v, prob_on, bins_hz, thr_v=0.5, thr_on=0.5, min_dur=0.05, fps=FPS):
    T = len(prob_v)
    v = prob_v > thr_v
    notes = []
    start = None
    for i in range(T):
        if v[i]:
            if start is None:
                start = i
                b = bins_hz[i]
            elif (prob_on[i] >= thr_on and i - start >= 2) or abs(bins_hz[i] - b) > 3.0:
                if (i - start) / fps >= min_dur:
                    notes.append((start / fps, i / fps, float(np.median(bins_hz[start:i]))))
                start = i
                b = bins_hz[i]
        elif start is not None:
            if (i - start) / fps >= min_dur:
                notes.append((start / fps, i / fps, float(np.median(bins_hz[start:i]))))
            start = None
    if start is not None and (T - start) / fps >= min_dur:
        notes.append((start / fps, T / fps, float(np.median(bins_hz[start:T]))))
    return notes


def write_notes(path, notes):
    with open(path, "w", encoding="utf-8") as fh:
        for s, e, p in notes:
            fh.write(f"{s:.4f} {e:.4f} {p:.2f}\n")


def run_eval(edir, outj):
    env = dict(os.environ)
    env["PYTHONPATH"] = PY314_SITE + os.pathsep + env.get("PYTHONPATH", "")   # mir_eval lives in the 3.14 user site
    res = subprocess.run([PY314, EVAL_PY, "--dir", edir, "--out", outj], env=env,
                         capture_output=True, text=True, timeout=900)
    if res.returncode != 0 or not os.path.exists(outj):
        log(f"  EVAL FAILED: {(res.stderr or res.stdout).strip()[:300]}")
        return None
    with open(outj, "r", encoding="utf-8") as fh:
        return json.load(fh)


@torch.no_grad()
def evaluate(model, dev_clips, epoch, run_dir, device, ref_table=None, subdir="eval"):
    model.eval()
    edir = os.path.join(run_dir, subdir)
    os.makedirs(edir, exist_ok=True)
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
        bins_hz = FMIN * (2.0 ** (p.argmax(-1) / BINS_PER_OCT))
        write_notes(os.path.join(edir, f"{c['name']}_est.txt"), decode_notes(pv, po, bins_hz))
        if ref_table and c["name"] in ref_table:
            ref = ref_table[c["name"]]        # human annotation, not the tracker npz labels
        else:
            ref = [(float(a), float(a) + float(d), float(f)) for a, f, d in c["notes"]]
        write_notes(os.path.join(edir, f"{c['name']}_ref.txt"), ref)
    outj = os.path.join(edir, f"score_epoch{epoch:03d}.json")
    sc = run_eval(edir, outj)
    if sc is None:
        return None
    model.train()
    return sc


# ------------------------------------------------------------------ train
def main():
    args = parse_args()
    os.makedirs(LOGS, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    want = {s.strip() for s in args.sources.split(",") if s.strip()}
    splits = {"train": [], "dev": [], "pseudo_dev": []}
    n_dropped = 0
    with open(os.path.join(DATA, "label_stats.csv"), "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "train" and r.get("src", r.get("source")) not in want:
                n_dropped += 1
                continue
            splits.setdefault(r["split"], []).append(r["name"])
    log(f"--sources {sorted(want)}: dropped {n_dropped} train clips from other sources")
    train_clips = load_clips(splits["train"])
    dev_clips = load_clips(splits["dev"])
    pseudo_clips = load_clips(splits.get("pseudo_dev", []))
    if not train_clips:
        raise SystemExit("no training clips: run labeller.py first")
    if not dev_clips:
        raise SystemExit("no vocadito dev clips in label_stats.csv")

    # ---- dev reference: HUMAN vocadito notes (a2 used the tracker npz notes here: wrong yardstick)
    a1_ref = dev_ref_table(dev_clips, "A1")
    a2_ref = dev_ref_table(dev_clips, "A2")
    missing = [c["name"] for c in dev_clips if c["name"] not in a1_ref]
    if missing:
        raise SystemExit(f"human notesA1 missing for dev clips: {missing}")
    if args.dev_ref == "npz":
        log("WARNING: --dev-ref npz: dev score is against tracker notes (the a2 bug), not human labels")
        a1_ref = {}
    else:
        log(f"dev reference = HUMAN notesA1 for {len(dev_clips)} clips; "
            f"npz (tracker) note counts {[int(len(c['notes'])) for c in dev_clips]} vs "
            f"human A1 {[len(a1_ref[c['name']]) for c in dev_clips]}")
    log(f"human A2 available for dev clips: {sorted(a2_ref)}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available")
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    assert "4060" in name, f"expected the RTX 4060 on GPU 0, got {name}"
    torch.backends.cuda.matmul.allow_tf32 = True

    model = V2MModel().to(device)
    nparam = count_params(model)

    if args.sanity_ckpt:
        # ---- sanity: score an existing checkpoint on the human dev reference, then stop
        ck = torch.load(args.sanity_ckpt, map_location="cpu")
        mk, uk = model.load_state_dict(ck["model"], strict=False)
        log(f"sanity: {args.sanity_ckpt} epoch {ck.get('epoch')} step {ck.get('step')} "
            f"missing={list(mk)[:8]} unexpected={list(uk)[:8]}")
        sdir = os.path.join(RUNS, args.run_name)
        t_s = time.time()
        sc = evaluate(model, dev_clips, 999, sdir, device, ref_table=a1_ref, subdir="sanity_human")
        if sc is None:
            raise SystemExit("sanity eval failed")
        out = {"ckpt": args.sanity_ckpt, "ckpt_epoch": ck.get("epoch"), "ckpt_step": ck.get("step"),
               "dev_ref": "human notesA1", "n_dev_clips": len(dev_clips),
               "COn": round(sc["COn"]["f1"], 4), "COnP": round(sc["COnP"]["f1"], 4),
               "COnPOff": round(sc["COnPOff"]["f1"], 4), "per_clip": sc["per_clip"],
               "missing_keys": list(mk), "unexpected_keys": list(uk),
               "minutes": round((time.time() - t_s) / 60, 2)}
        cdir = os.path.join(sdir, "human_ceiling")     # A2 notes scored against the A1 reference
        os.makedirs(cdir, exist_ok=True)
        npair = 0
        for c in dev_clips:
            if c["name"] in a2_ref and c["name"] in a1_ref:
                write_notes(os.path.join(cdir, f"{c['name']}_est.txt"), a2_ref[c["name"]])
                write_notes(os.path.join(cdir, f"{c['name']}_ref.txt"), a1_ref[c["name"]])
                npair += 1
        ceil = run_eval(cdir, os.path.join(cdir, "score.json"))
        if ceil is not None:
            out["human_ceiling_A2_vs_A1"] = {"COn": round(ceil["COn"]["f1"], 4),
                                             "COnP": round(ceil["COnP"]["f1"], 4),
                                             "COnPOff": round(ceil["COnPOff"]["f1"], 4),
                                             "n_clips": npair}
        with open(os.path.join(PROJ, "sanity_v1b.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        log(f"SANITY v1b best.pt vs HUMAN dev ref: COn {out['COn']:.4f} COnP {out['COnP']:.4f} "
            f"COnPOff {out['COnPOff']:.4f} ({len(dev_clips)} clips)")
        if "human_ceiling_A2_vs_A1" in out:
            hc = out["human_ceiling_A2_vs_A1"]
            log(f"HUMAN CEILING A2 vs A1: COn {hc['COn']:.4f} COnP {hc['COnP']:.4f} "
                f"COnPOff {hc['COnPOff']:.4f} ({npair} clips)")
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))

    run_dir = os.path.join(RUNS, args.run_name)
    ckpt_dir = os.path.join(run_dir, "ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)

    total_audio = sum(c["mel"].shape[1] for c in train_clips) / FPS
    log(f"=== V2M v1 start: device={name} params={nparam/1e6:.2f}M "
        f"train {len(train_clips)} clips ({total_audio/60:.2f} min) dev {len(dev_clips)} clips "
        f"batch={args.batch} win={args.win} lr={args.lr} smoke={args.smoke}")
    log(f"data: v1c manifest ({len(train_clips)} train / {len(dev_clips)} vocadito dev / "
        f"{len(pseudo_clips)} pseudo-dev); trusted eval = vocadito dev only; run_dir={run_dir}")

    start_epoch = 0
    gstep = 0
    best = -1.0
    best_step = 0
    best_epoch = 0
    best_f1s = (0.0, 0.0, 0.0)
    t_start = time.time()
    latest_path = os.path.join(ckpt_dir, "latest.pt")
    if args.resume and os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"]
        gstep = ck["step"]
        best = ck.get("best", -1.0)
        log(f"resumed from {latest_path}: epoch {start_epoch}, step {gstep}, best {best:.4f}")

    if args.smoke:
        idx = make_index(train_clips, args.win, args.stride)
        rng.shuffle(idx)
        model.train()
        t0 = time.time()
        run_loss = 0.0
        for step in range(1, args.smoke_steps + 1):
            chunk = idx[(step * 16) % max(1, len(idx) - 16):][:16]
            if len(chunk) < 2:
                chunk = idx[:16]
            x, bins, voi, on, off = get_batch(train_clips, chunk, args.win, rng)
            x, bins, voi, on, off = x.to(device), bins.to(device), voi.to(device), on.to(device), off.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, v, o, f = model(x)
            lp = torch.nn.functional.cross_entropy(p[voi > 0.5].float(), bins[voi > 0.5],
                                                   label_smoothing=0.05)
            lv = torch.nn.functional.binary_cross_entropy_with_logits(v.float(), voi)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(
                o.float(), on, pos_weight=torch.tensor(8.0, device=device))
            lf = torch.nn.functional.binary_cross_entropy_with_logits(
                f.float(), off, pos_weight=torch.tensor(8.0, device=device))
            loss = lp + 0.5 * lv + 0.5 * lo + 0.25 * lf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run_loss += float(loss.detach())
            if step % 10 == 0 or step == 1:
                log(f"smoke step {step:4d} loss {float(loss):.4f} (avg {run_loss/min(step,10):.4f}) "
                    f"pitch {float(lp):.3f} voice {float(lv):.3f} on {float(lo):.3f} off {float(lf):.3f} "
                    f"{time.time()-t0:.1f}s")
                run_loss = 0.0
        log(f"smoke done: {args.smoke_steps} steps in {time.time()-t0:.1f}s, "
            f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
        return

    steps_per_epoch = max(1, len(make_index(train_clips, args.win, args.stride)) // args.batch)
    total_steps = max(1, steps_per_epoch * args.epochs)
    log(f"steps/epoch {steps_per_epoch}, total steps {total_steps}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        idx = make_index(train_clips, args.win, args.stride)
        rng.shuffle(idx)
        t0 = time.time()
        agg = 0.0
        n = 0
        for s in range(0, len(idx) - args.batch + 1, args.batch):
            lr = args.lr * (min(1.0, (gstep + 1) / 200.0)) * \
                (1.0 if gstep < 200 else
                 0.5 * (1 + math.cos(math.pi * min(1.0, (gstep - 200) / max(1, total_steps - 200)))))
            for g in opt.param_groups:
                g["lr"] = lr
            x, bins, voi, on, off = get_batch(train_clips, idx[s:s + args.batch], args.win, rng)
            x, bins, voi, on, off = x.to(device), bins.to(device), voi.to(device), on.to(device), off.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, v, o, f = model(x)
            lp = torch.nn.functional.cross_entropy(p[voi > 0.5].float(), bins[voi > 0.5],
                                                   label_smoothing=0.05)
            lv = torch.nn.functional.binary_cross_entropy_with_logits(v.float(), voi)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(
                o.float(), on, pos_weight=torch.tensor(8.0, device=device))
            lf = torch.nn.functional.binary_cross_entropy_with_logits(
                f.float(), off, pos_weight=torch.tensor(8.0, device=device))
            loss = lp + 0.5 * lv + 0.5 * lo + 0.25 * lf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            gstep += 1
            agg += float(loss.detach())
            n += 1

        sc = evaluate(model, dev_clips, epoch, run_dir, device, ref_table=a1_ref)
        if sc is None:
            f1s = (0.0, 0.0, 0.0)
        else:
            f1s = (sc["COn"]["f1"], sc["COnP"]["f1"], sc["COnPOff"]["f1"])
        score = 0.5 * (f1s[1] + f1s[2])          # selection metric: mean of dev COnP and COnPOff
        with open(os.path.join(run_dir, "dev_score.jsonl"), "a", encoding="utf-8") as dh:
            dh.write(json.dumps({"epoch": epoch + 1, "step": gstep, "COn": round(f1s[0], 4),
                                 "COnP": round(f1s[1], 4), "COnPOff": round(f1s[2], 4),
                                 "score": round(score, 4),
                                 "minutes": round((time.time() - t_start) / 60, 3)}) + "\n")
        ptxt = ""
        if pseudo_clips:
            psc = evaluate(model, pseudo_clips, epoch, os.path.join(run_dir, "pseudo"), device)
            if psc is not None:
                ptxt = (f" | pseudo-dev (tracker agreement, NOT accuracy) COn {psc['COn']['f1']:.4f} "
                        f"COnP {psc['COnP']['f1']:.4f} COnPOff {psc['COnPOff']['f1']:.4f}")
                with open(os.path.join(RUNS, args.run_name, "pseudo_score.jsonl"), "a",
                          encoding="utf-8") as pfh:
                    pfh.write(json.dumps({"epoch": epoch + 1, "COn": psc["COn"]["f1"],
                                          "COnP": psc["COnP"]["f1"],
                                          "COnPOff": psc["COnPOff"]["f1"]}) + "\n")
        log(f"epoch {epoch+1}/{args.epochs} step {gstep} loss {agg/max(1,n):.4f} lr {lr:.2e} "
            f"dev COn {f1s[0]:.4f} COnP {f1s[1]:.4f} COnPOff {f1s[2]:.4f} score {score:.4f} "
            f"{(time.time()-t0)/60:.2f} min peakVRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB"
            + ptxt)

        ck = {"model": {k: v2.cpu() for k, v2 in model.state_dict().items()},
              "opt": opt.state_dict(), "epoch": epoch + 1, "step": gstep,
              "best": best, "args": vars(args)}
        torch.save(ck, latest_path)
        if score > best:
            best = score
            best_step = gstep
            best_epoch = epoch + 1
            best_f1s = f1s
            bad = 0
            torch.save(ck, os.path.join(ckpt_dir, "best.pt"))
            log(f"  new best score (mean COnP/COnPOff) {best:.4f} -> best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                log(f"EARLY STOP at epoch {epoch+1}: no dev improvement for {bad} epochs "
                    f"(patience {args.patience}), best score {best:.4f}")
                break

    # best checkpoint scored once against annotator A2 (A1-vs-A2 spread shows the human ceiling)
    a2_sc = None
    best_path = os.path.join(ckpt_dir, "best.pt")
    if os.path.exists(best_path) and a2_ref:
        bck = torch.load(best_path, map_location="cpu")
        model.load_state_dict(bck["model"])
        a2_sc = evaluate(model, dev_clips, 998, run_dir, device, ref_table=a2_ref, subdir="eval_a2")
        if a2_sc is not None:
            log(f"best.pt scored vs HUMAN notesA2: COn {a2_sc['COn']['f1']:.4f} "
                f"COnP {a2_sc['COnP']['f1']:.4f} COnPOff {a2_sc['COnPOff']['f1']:.4f}")

    mins = (time.time() - t_start) / 60
    summ = {"run": args.run_name, "sources": args.sources, "train_clips": len(train_clips),
            "seed": args.seed, "dev_ref": "human_a1" if a1_ref else "npz",
            "minutes": round(mins, 2), "steps": gstep, "best_score": round(best, 4),
            "best_epoch": best_epoch, "best_step": best_step,
            "best_COn": round(best_f1s[0], 4), "best_COnP": round(best_f1s[1], 4),
            "best_COnPOff": round(best_f1s[2], 4),
            "best_COnP_A2": round(a2_sc["COnP"]["f1"], 4) if a2_sc else None,
            "best_COnPOff_A2": round(a2_sc["COnPOff"]["f1"], 4) if a2_sc else None}
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=1)
    log(f"=== V2M v2a2 done: run {args.run_name} sources {args.sources} {mins:.2f} min, step {gstep}, "
        f"best {best:.4f} at epoch {best_epoch} step {best_step} "
        f"COnP {best_f1s[1]:.4f} COnPOff {best_f1s[2]:.4f}")


if __name__ == "__main__":
    main()
