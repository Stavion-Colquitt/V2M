"""V3 STEP 0 / PART 1d: phoneme-level boundaries on vocadito vs human note onsets.

CTC phoneme model: facebook/wav2vec2-lv-60-espeak-cv-ft (wav2vec2 large, ~1.2 GB download).
Eval only, 4060 only (asserted), falls back to CPU.

Measures exactly what part1 measured for Whisper word boundaries, but on
phoneme segment starts (all phonemes and vowels only) so the two can be compared.
Frame hop 20 ms -> +-50 ms is +-2.5 frames, so treat 50 ms as the resolution limit.

Run: python -u part1d_phoneme_timing.py
"""
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import glob
import json
import re
import time

import numpy as np
import librosa
import soundfile as sf
import torch

VOC = r"D:\Datasets\vocadito"
OUT = r"C:\Users\stavi\Projects\v2m\v3_step0"
SR = 16000
MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
VOWELS = set("aɑæɐɒeɛɘiɪɨoɔɵuʊʉʌɜəɚɝyøœɤɯ") | set("AEIOU")


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def load_mono(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return np.ascontiguousarray(y, np.float32)


def read_notes_a1(tid):
    path = os.path.join(VOC, "Annotations", "Notes", f"vocadito_{tid}_notesA1.csv")
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.replace(";", ",").replace("\t", ",").strip().split(",")
            if len(p) < 3:
                continue
            try:
                s, f, d = float(p[0]), float(p[1]), float(p[2])
            except ValueError:
                continue
            if d > 0 and f > 0:
                out.append((s, s + d, f))
    out.sort()
    return out


def near(pts, ref):
    if len(ref) == 0 or len(pts) == 0:
        return np.zeros(0)
    idx = np.clip(np.searchsorted(ref, pts), 0, len(ref) - 1)
    d = np.abs(ref[idx] - pts)
    if len(ref) > 1:
        d = np.minimum(d, np.abs(ref[np.maximum(idx - 1, 0)] - pts))
    return d


def main():
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    assert "4060" in name, f"4060 only, got {name}"
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(device).eval().half()
    tok = proc.tokenizer
    vocab = tok.get_vocab()
    inv = {v: k for k, v in vocab.items()}
    pad = tok.pad_token_id
    log(f"loaded {MODEL} in {time.time()-t0:.0f}s on {name} "
        f"(VRAM {torch.cuda.memory_allocated()/2**30:.2f} GB), vocab {len(vocab)}")

    tids = sorted({os.path.basename(p).split("_")[1].replace(".wav", "")
                   for p in glob.glob(os.path.join(VOC, "Audio", "vocadito_*.wav"))}, key=int)
    rows = []
    agg = {w: {"all": [], "vow": [], "rev_all": [], "rev_vow": []} for w in (0.05, 0.10)}
    for tid in tids:
        notes = read_notes_a1(tid)
        y = load_mono(os.path.join(VOC, "Audio", f"vocadito_{tid}.wav"))
        feats = proc(y, sampling_rate=SR, return_tensors="pt").input_values.to(device).half()
        with torch.no_grad():
            logits = model(feats).logits[0].float().cpu().numpy()
        ids = logits.argmax(-1)
        fps = len(ids) / (len(y) / SR)
        # collapse repeats, drop blanks -> segments
        segs = []
        i, n = 0, len(ids)
        while i < n:
            cur = ids[i]
            j = i
            while j + 1 < n and ids[j + 1] == cur:
                j += 1
            if cur != pad:
                lab = inv.get(int(cur), "")
                segs.append((i / fps, (j + 1) / fps, lab))
            i = j + 1
        all_starts = np.array([s[0] for s in segs])
        vow_starts = np.array([s[0] for s in segs if s[2] and any(ch in VOWELS for ch in s[2])])
        onsets = np.array([n0[0] for n0 in notes])
        row = {"id": int(tid), "dur_s": round(len(y) / SR, 2), "n_notes": len(notes),
               "n_segments": len(segs), "n_vowel_segments": int(len(vow_starts)),
               "phone_rate_hz": round(len(segs) / (len(y) / SR), 2),
               "fps": round(fps, 2),
               "ipa_head": " ".join(s[2] for s in segs[:25])}
        for w in (0.05, 0.10):
            d_all = near(onsets, all_starts)
            d_vow = near(onsets, vow_starts)
            r_all = near(all_starts, onsets)
            r_vow = near(vow_starts, onsets)
            row[f"hit_{int(w*1000)}"] = {
                "onset_to_phoneme_start": float((d_all <= w).mean()) if len(d_all) else None,
                "onset_to_vowel_start": float((d_vow <= w).mean()) if len(d_vow) else None,
                "phoneme_start_to_onset": float((r_all <= w).mean()) if len(r_all) else None,
                "vowel_start_to_onset": float((r_vow <= w).mean()) if len(r_vow) else None,
                "chance_phoneme": min(1.0, 2.0 * w * len(all_starts) / (len(y) / SR)),
                "chance_vowel": min(1.0, 2.0 * w * len(vow_starts) / (len(y) / SR)),
                "median_onset_to_vowel_ms": float(np.median(d_vow) * 1000) if len(d_vow) else None}
            a = agg[w]
            for k, v in (("all", d_all), ("vow", d_vow), ("rev_all", r_all), ("rev_vow", r_vow)):
                if len(v):
                    a[k].append(float((v <= w).mean()))
        rows.append(row)
        log(f"vocadito_{tid:>2s} segs {len(segs):3d} vowels {len(vow_starts):3d} "
            f"hit100 all {row['hit_100']['onset_to_phoneme_start']:.3f} "
            f"vow {row['hit_100']['onset_to_vowel_start']}")
    summary = {str(int(w * 1000)): {k: (float(np.mean(v)) if v else None) for k, v in agg[w].items()}
               for w in (0.05, 0.10)}
    for w in (0.05, 0.10):
        k = str(int(w * 1000))
        for key in ("chance_phoneme", "chance_vowel"):
            vals = [r[f"hit_{k}"][key] for r in rows if r.get(f"hit_{k}") and r[f"hit_{k}"].get(key) is not None]
            summary[k][key] = float(np.mean(vals)) if vals else None
    out = {"model": MODEL, "device": name, "frame_hop_ms": 20, "vowel_set": "".join(sorted(VOWELS)),
           "summary": summary, "per_clip": rows}
    with open(os.path.join(OUT, "results_part1d_phoneme.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log("summary " + json.dumps(summary))
    log("wrote results_part1d_phoneme.json")


if __name__ == "__main__":
    main()
