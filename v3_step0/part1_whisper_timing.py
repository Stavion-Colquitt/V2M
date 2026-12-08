"""V3 STEP 0 / PART 1: does Whisper give usable vowel/word TIMING on singing?

Eval only. No training. GPU = RTX 4060 only (CUDA_VISIBLE_DEVICES=0, PCI bus order),
falls back to CPU if ctranslate2 cannot use the GPU.

(a) vocadito: whisper word timestamps vs provided lyrics -> WER (informational).
(b) vocadito: human note onsets (notesA1) vs whisper word start/end boundaries
    (+-50 ms, +-100 ms) and the reverse direction.
(c) Stavion's 15 de-duplicated own leads (first 60 s): words/s, fraction of voiced
    time covered by whisper word spans (voiced frames from v1c labeller.track),
    first 15 words of each transcript.

Run: py -3.12 -u part1_whisper_timing.py [--model small.en]
"""
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse
import csv
import glob
import json
import re
import sys
import time

import numpy as np
import librosa
import soundfile as sf

V1C = r"C:\Users\stavi\Projects\v2m\v1c"
OUT = r"C:\Users\stavi\Projects\v2m\v3_step0"
VOC = r"D:\Datasets\vocadito"
RESULTS_CSV = os.path.join(V1C, "measure", "results.csv")
sys.path.insert(0, V1C)

SR = 16000
FPS = 100.0
WIN = (0.05, 0.10)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_mono(path, max_sec=None):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if max_sec:
        y = y[:int(round(max_sec * sr))]
    if sr != SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=SR,
                             res_type="soxr_hq")
    return np.ascontiguousarray(y, dtype=np.float32)


def norm_words(text):
    t = text.lower().replace("\u2019", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return [w for w in t.split() if w]


def edit_counts(ref, hyp):
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1))
        prev = cur
    return prev[m]


def read_lyrics(tid):
    path = os.path.join(VOC, "Annotations", "Lyrics", f"vocadito_{tid}_lyrics.txt")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def read_notes_a1(tid):
    path = os.path.join(VOC, "Annotations", "Notes", f"vocadito_{tid}_notesA1.csv")
    notes = []
    if not os.path.exists(path):
        return notes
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
                notes.append((s, s + d, f))
    notes.sort()
    return notes


def transcribe(model, y, beam=1, lang=None):
    segs, info = model.transcribe(y, language=lang, beam_size=beam, word_timestamps=True,
                                  vad_filter=False, condition_on_previous_text=False)
    words, segs_out = [], []
    for s in segs:
        txt = (s.text or "").strip()
        segs_out.append(txt)
        for w in (s.words or []):
            tok = (w.word or "").strip()
            if norm_words(tok):
                words.append({"w": tok, "start": float(w.start), "end": float(w.end),
                              "p": float(getattr(w, "probability", 0.0) or 0.0)})
    return words, segs_out, getattr(info, "duration", None)


def hit_stats(notes, words, win):
    """note onset -> whisper start/end boundary within +-win; reverse direction."""
    starts = np.array([w["start"] for w in words], dtype=float)
    ends = np.array([w["end"] for w in words], dtype=float)
    bounds = np.sort(np.concatenate([starts, ends])) if len(words) else np.zeros(0)
    onsets = np.array([n[0] for n in notes], dtype=float)
    if len(bounds) == 0 or len(onsets) == 0:
        return None

    def near_nearest(pts, ref):
        idx = np.clip(np.searchsorted(ref, pts), 0, len(ref) - 1)
        dist = np.abs(ref[idx] - pts)
        if len(ref) > 1:
            d2 = np.abs(ref[np.maximum(idx - 1, 0)] - pts)
            dist = np.minimum(dist, d2)
        return dist

    d_any = near_nearest(onsets, bounds)
    d_start = near_nearest(onsets, starts)
    d_end = near_nearest(onsets, ends)
    # is the onset inside some whisper word span (start <= t < end)
    inside = 0
    for t in onsets:
        j = np.searchsorted(starts, t, side="right") - 1
        if j >= 0 and ends[j] > t:
            inside += 1
    # reverse: whisper word start -> human onset nearby
    d_rev = near_nearest(starts, onsets)
    # chance baseline: uniform random boundary of 2*n_words boundaries over T
    T = float(max(bounds.max(), onsets.max())) if len(bounds) else 0.0
    chance = min(1.0, 2.0 * win * (2.0 * len(words)) / T) if T > 0 else None
    return {"win": win,
            "onset_to_any_boundary": float((d_any <= win).mean()),
            "onset_to_word_start": float((d_start <= win).mean()),
            "onset_to_word_end": float((d_end <= win).mean()),
            "onset_inside_word_span": inside / len(onsets),
            "median_dist_onset_to_boundary_ms": float(np.median(d_any) * 1000.0),
            "word_start_to_onset": float((d_rev <= win).mean()),
            "chance_any_boundary": chance,
            "n_onsets": int(len(onsets)), "n_words": int(len(words))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small.en")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from faster_whisper import WhisperModel
    t0 = time.time()
    model, dev = None, None
    probe = (0.01 * np.random.randn(SR)).astype(np.float32)
    for where, ct in (("cuda", "float16"), ("cpu", "int8")):
        try:
            m = WhisperModel(args.model, device=where, compute_type=ct)
            list(m.transcribe(probe, beam_size=1, word_timestamps=True)[0])
            model, dev = m, where
            break
        except Exception as e:
            log(f"whisper {where}/{ct} failed: {type(e).__name__}: {e}")
    if model is None:
        raise SystemExit("whisper could not run on cuda or cpu")
    log(f"whisper {args.model} ready on {dev} in {time.time()-t0:.1f}s")

    # ---------------- (a) + (b) vocadito ----------------
    tids = sorted({os.path.basename(p).split("_")[1].replace(".wav", "")
                   for p in glob.glob(os.path.join(VOC, "Audio", "vocadito_*.wav"))}, key=int)
    rows = []
    tot_err = tot_ref = 0
    agg = {w: {"onset_any": [], "onset_start": [], "onset_end": [], "inside": [],
               "rev": [], "chance": [], "n_on": 0, "n_w": 0, "med": []} for w in WIN}
    for tid in tids:
        wav = os.path.join(VOC, "Audio", f"vocadito_{tid}.wav")
        lyrics = read_lyrics(tid)
        notes = read_notes_a1(tid)
        try:
            y = load_mono(wav)
            words, segs, dur = transcribe(model, y, lang=None)
        except Exception as e:
            log(f"vocadito_{tid} FAIL {type(e).__name__}: {e}")
            rows.append({"id": int(tid), "error": f"{type(e).__name__}: {e}"})
            continue
        hyp_words = [w["w"] for w in words]
        row = {"id": int(tid), "dur_s": round(len(y) / SR, 2), "n_notes_A1": len(notes),
               "n_whisper_words": len(words),
               "wps_hyp": round(len(words) / (len(y) / SR), 3) if len(y) else None,
               "transcript": " ".join(hyp_words)[:400]}
        if lyrics:
            ref = norm_words(lyrics)
            hyp = norm_words(" ".join(hyp_words))
            err = edit_counts(ref, hyp)
            tot_err += err
            tot_ref += len(ref)
            row.update({"n_lyric_words": len(ref), "wer": round(err / max(1, len(ref)), 3)})
        for w in WIN:
            hs = hit_stats(notes, words, w)
            row[f"hit_{int(w*1000)}ms"] = hs
            if hs:
                a = agg[w]
                a["onset_any"].append(hs["onset_to_any_boundary"])
                a["onset_start"].append(hs["onset_to_word_start"])
                a["onset_end"].append(hs["onset_to_word_end"])
                a["inside"].append(hs["onset_inside_word_span"])
                a["rev"].append(hs["word_start_to_onset"])
                if hs["chance_any_boundary"]:
                    a["chance"].append(hs["chance_any_boundary"])
                a["n_on"] += hs["n_onsets"]
                a["n_w"] += hs["n_words"]
                a["med"].append(hs["median_dist_onset_to_boundary_ms"])
        rows.append(row)
        log(f"vocadito_{tid:>2s} {len(y)/SR:5.1f}s notes {len(notes):3d} words {len(words):3d} "
            f"WER {row.get('wer', '-')} hit100 {row.get('hit_100ms', {}).get('onset_to_any_boundary') if row.get('hit_100ms') else '-'}")
    voc_summary = {"n_clips": len([r for r in rows if "error" not in r]),
                   "corpus_wer": tot_err / max(1, tot_ref), "total_ref_words": tot_ref,
                   "total_errors": tot_err, "model": args.model, "device": dev}
    for w in WIN:
        a = agg[w]
        ms = int(w * 1000)
        voc_summary[f"{ms}ms"] = {
            "onset_to_any_boundary": float(np.mean(a["onset_any"])) if a["onset_any"] else None,
            "onset_to_word_start": float(np.mean(a["onset_start"])) if a["onset_start"] else None,
            "onset_to_word_end": float(np.mean(a["onset_end"])) if a["onset_end"] else None,
            "onset_inside_word_span": float(np.mean(a["inside"])) if a["inside"] else None,
            "word_start_to_onset": float(np.mean(a["rev"])) if a["rev"] else None,
            "chance_any_boundary": float(np.mean(a["chance"])) if a["chance"] else None,
            "median_dist_ms": float(np.median(a["med"])) if a["med"] else None,
            "n_onsets": a["n_on"], "n_words": a["n_w"]}
    log("vocadito: " + json.dumps({k: v for k, v in voc_summary.items() if k != "per_clip"},
                                  indent=0, default=str))

    # ---------------- (c) own leads ----------------
    with open(RESULTS_CSV, "r", encoding="utf-8") as fh:
        own = [r for r in csv.DictReader(fh) if r["group"] == "own_lead"]
    own = own[:15]
    import labeller
    TOL = 30.0
    own_rows = []
    for i, r in enumerate(own):
        path = r["path"]
        try:
            y = load_mono(path, max_sec=60.0)
            t1 = time.time()
            words, segs, dur = transcribe(model, y, lang="en")
            f0, kept, tstats = labeller.track(y, TOL)
            T = min(len(f0), int(len(y) / SR * FPS))
            kept = np.asarray(kept[:T], bool)
            covered = np.zeros(T, bool)
            for w in words:
                a = max(0, int(round(w["start"] * FPS)))
                b = min(T, int(round(w["end"] * FPS)))
                if b > a:
                    covered[a:b] = True
            voiced_n = int(kept.sum())
            cov = float((kept & covered).sum() / voiced_n) if voiced_n else None
            w_in_voiced = float((covered & kept).sum() / max(1, int(covered.sum())))
            row = {"file": r["file"], "dur_s": round(len(y) / SR, 2),
                   "voiced_s": round(voiced_n / FPS, 2),
                   "n_words": len(words),
                   "words_per_s": round(len(words) / (len(y) / SR), 3),
                   "words_per_s_voiced": round(len(words) / max(0.1, voiced_n / FPS), 3),
                   "voiced_covered_by_words": cov,
                   "word_time_on_voiced": w_in_voiced,
                   "first15": " ".join(w["w"] for w in words[:15]),
                   "transcript_head": " ".join(segs)[:300],
                   "sec_per_60s_clip": round(time.time() - t1, 1)}
        except Exception as e:
            row = {"file": r["file"], "error": f"{type(e).__name__}: {e}"}
        own_rows.append(row)
        log(f"own {i+1}/15 {r['file'][:34]:34s} words {row.get('n_words')} "
            f"wps {row.get('words_per_s')} cov {row.get('voiced_covered_by_words')}")

    def m(k):
        v = [r[k] for r in own_rows if r.get(k) is not None]
        return float(np.mean(v)) if v else None

    own_summary = {"n_files": len([r for r in own_rows if "error" not in r]),
                   "words_per_s_mean": m("words_per_s"),
                   "words_per_s_voiced_mean": m("words_per_s_voiced"),
                   "voiced_covered_by_words_mean": m("voiced_covered_by_words"),
                   "word_time_on_voiced_mean": m("word_time_on_voiced"),
                   "voiced_s_mean": m("voiced_s")}
    log("own: " + json.dumps(own_summary))

    out = {"model": args.model, "device": dev, "whisper_model_download": "none (cached Systran/faster-whisper-small.en)",
           "vocadito": voc_summary, "vocadito_per_clip": rows,
           "own_lead": own_summary, "own_lead_per_file": own_rows}
    with open(os.path.join(OUT, "results_part1_whisper.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log(f"wrote {os.path.join(OUT, 'results_part1_whisper.json')}")


if __name__ == "__main__":
    main()
