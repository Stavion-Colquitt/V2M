"""V3 STEP 0: assemble summary.md + results.json from the part JSONs."""
import glob
import json
import os

V2M = r"C:\Users\stavi\Projects\v2m"
OUT = os.path.join(V2M, "v3_step0")
VOC = r"D:\Datasets\vocadito"


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def human_dev_notes():
    names = ["vocadito_12", "vocadito_16", "vocadito_20", "vocadito_24", "vocadito_28",
             "vocadito_32", "vocadito_36", "vocadito_4", "vocadito_40", "vocadito_8"]
    counts = {}
    for n in names:
        p = os.path.join(VOC, "Annotations", "Notes", f"{n}_notesA1.csv")
        if os.path.exists(p):
            counts[n] = sum(1 for ln in open(p, encoding="utf-8", errors="replace") if ln.strip())
    return counts


def pct(v):
    return "n/a" if v is None else f"{100*v:.1f}%"


def f4(v):
    return "n/a" if v is None else f"{v:.4f}"


def main():
    w = load("results_part1_whisper.json")
    ph = load("results_part1d_phoneme.json")
    sw = load("results_part2_sweep.json")
    merged = {"part1_whisper": w, "part1d_phoneme": ph, "part2_sweep": sw,
              "human_dev_notes_per_file": human_dev_notes()}
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=1)

    L = []
    L.append("# V2M V3 STEP 0: Whisper timing on singing + decode post-processing sweep\n")
    L.append("Eval only, no training. Model for Part 2: v1b best.pt, epoch 44 "
             "(`v1b\\runs\\v2m_v1b\\ckpt\\best.pt`), 4060 only. "
             "Scripts: `part1_whisper_timing.py`, `part1d_phoneme_timing.py`, `part2_decode_sweep.py`, "
             "`build_summary.py`. Raw numbers: `results.json` plus the per-part JSONs.\n")

    # ---------------- PART 1 ----------------
    L.append("## Part 1: Whisper word/vowel timing on singing\n")
    if w:
        L.append(f"- Whisper: `{w['model']}` via faster-whisper, **{w['device']}** "
                 f"(GPU float16 failed: ctranslate2 wants cublas64_12.dll, machine has CUDA 13; "
                 f"ran CPU int8). Model was already in the HF cache, no download.")
        L.append("- Whisper word timestamps; vocadito = 39 clips with lyrics + 40 with notesA1 "
                 "(vocadito_13 has no lyrics file).\n")
        v = w["vocadito"]
        L.append("### (a)+(b) vocadito: WER and note-onset timing\n")
        L.append("| metric (mean over clips) | ±50 ms | ±100 ms |")
        L.append("|---|---|---|")
        for key, label in (("onset_to_any_boundary", "human note onset -> any Whisper boundary (start or end)"),
                           ("onset_to_word_start", "human note onset -> Whisper word start"),
                           ("onset_to_word_end", "human note onset -> Whisper word end"),
                           ("onset_inside_word_span", "human note onset inside some Whisper word span"),
                           ("word_start_to_onset", "reverse: Whisper word start -> human onset")):
            L.append(f"| {label} | {pct(v['50ms'][key])} | {pct(v['100ms'][key])} |")
        L.append(f"| chance level for 'any boundary' | {pct(v['50ms']['chance_any_boundary'])} | "
                 f"{pct(v['100ms']['chance_any_boundary'])} |")
        L.append("")
        L.append(f"- Corpus WER vs provided lyrics: **{100*v['corpus_wer']:.1f}%** "
                 f"({v['total_errors']} errors / {v['total_ref_words']} reference words, "
                 f"{v['n_clips']} clips). Informational only: the lyrics are Tagalog/Filipino words, "
                 f"Whisper here is English-only (`small.en`), so this number mostly measures language "
                 f"mismatch, not timing.")
        L.append(f"- Median |onset - nearest Whisper boundary|: "
                 f"{v['100ms']['median_dist_ms']:.0f} ms; total {v['100ms']['n_onsets']} onsets vs "
                 f"{v['100ms']['n_words']} Whisper words.")
        L.append("")
        L.append("Per clip:\n")
        L.append("| clip | dur s | notesA1 | Whisper words | WER | onset->bound ±100 ms |")
        L.append("|---|---|---|---|---|---|")
        for r in w["vocadito_per_clip"]:
            if "error" in r:
                L.append(f"| {r['id']} | - | - | - | - | FAILED {r['error'][:40]} |")
                continue
            h = r.get("hit_100ms") or {}
            L.append(f"| vocadito_{r['id']} | {r['dur_s']} | {r['n_notes_A1']} | {r['n_whisper_words']} | "
                     f"{r.get('wer', 'n/a')} | {pct(h.get('onset_to_any_boundary'))} |")
        L.append("")
        c = w["own_lead"]
        L.append("### (c) 15 own leads (first 60 s, no lyrics available)\n")
        L.append(f"- Mean words per second: **{c['words_per_s_mean']:.2f}** "
                 f"(per voiced second: {c['words_per_s_voiced_mean']:.2f}; mean voiced time "
                 f"{c['voiced_s_mean']:.1f} s of 60 s)")
        L.append(f"- Voiced time covered by Whisper word spans: "
                 f"**{pct(c['voiced_covered_by_words_mean'])}** (voiced frames from `v1c\\labeller.py track()`)")
        L.append(f"- Whisper word time that lands on voiced frames: {pct(c['word_time_on_voiced_mean'])}\n")
        L.append("| file | words | words/s | voiced s | voiced covered | first 15 words |")
        L.append("|---|---|---|---|---|---|")
        for r in w["own_lead_per_file"]:
            if "error" in r:
                L.append(f"| {r['file']} | - | - | - | - | FAILED {r['error'][:50]} |")
                continue
            L.append(f"| {r['file'][:40]} | {r['n_words']} | {r['words_per_s']:.2f} | {r['voiced_s']:.1f} | "
                     f"{pct(r['voiced_covered_by_words'])} | {r['first15'][:90]} |")
        L.append("")

    if ph:
        L.append("### (d) phoneme CTC model as a boundary source\n")
        L.append(f"- Model `{ph['model']}` (transformers Wav2Vec2ForCTC, 300 M params, "
                 f"~1.2 GB download), device **{ph['device']}**, frame hop {ph['frame_hop_ms']} ms.")
        L.append("- A 'segment start' = first non-blank frame of a collapsed CTC phoneme segment. "
                 f"Vowels = phoneme symbols in `{ph['vowel_set']}`.\n")
        L.append("| boundary source (vocadito, mean over clips) | ±50 ms | ±100 ms |")
        L.append("|---|---|---|")
        s = ph["summary"]
        for key, label in (("all", "human onset -> phoneme segment start (all phonemes)"),
                           ("vow", "human onset -> VOWEL segment start"),
                           ("rev_all", "reverse: phoneme start -> human onset"),
                           ("rev_vow", "reverse: vowel start -> human onset")):
            L.append(f"| {label} | {pct(s['50'][key])} | {pct(s['100'][key])} |")
        L.append(f"| chance level, all phonemes | {pct(s['50'].get('chance_phoneme'))} | "
                 f"{pct(s['100'].get('chance_phoneme'))} |")
        L.append(f"| chance level, vowels only | {pct(s['50'].get('chance_vowel'))} | "
                 f"{pct(s['100'].get('chance_vowel'))} |")
        L.append("")
        if w:
            vv = w["vocadito"]
            L.append("| human onset -> boundary (vocadito) | ±50 ms | x chance | ±100 ms | x chance |")
            L.append("|---|---|---|---|---|")
            cand = [("Whisper word start or end",
                     vv["50ms"]["onset_to_any_boundary"], vv["50ms"]["chance_any_boundary"],
                     vv["100ms"]["onset_to_any_boundary"], vv["100ms"]["chance_any_boundary"]),
                    ("Whisper word start only",
                     vv["50ms"]["onset_to_word_start"], vv["50ms"]["chance_any_boundary"],
                     vv["100ms"]["onset_to_word_start"], vv["100ms"]["chance_any_boundary"]),
                    ("CTC phoneme segment start",
                     s["50"]["all"], s["50"].get("chance_phoneme"),
                     s["100"]["all"], s["100"].get("chance_phoneme")),
                    ("CTC VOWEL segment start",
                     s["50"]["vow"], s["50"].get("chance_vowel"),
                     s["100"]["vow"], s["100"].get("chance_vowel"))]
            for label, a50, c50, a100, c100 in cand:
                r50 = f"{a50/c50:.2f}x" if (a50 and c50) else "n/a"
                r100 = f"{a100/c100:.2f}x" if (a100 and c100) else "n/a"
                L.append(f"| {label} | {pct(a50)} | {r50} | {pct(a100)} | {r100} |")
            L.append("")
            L.append("x chance = hit rate divided by the rate you would get from random boundaries at the same "
                     "density (2*w*n_boundaries/T). Below 1.0 means the boundaries carry no onset information. "
                     "Whisper word boundaries sit *below* chance on vocadito, i.e. they are not merely "
                     "uninformative, they land away from the note onsets; CTC vowel starts are ~2.3x chance at "
                     "±50 ms and ~1.8x at ±100 ms.\n")
        L.append("| clip | phoneme segments | vowel segments | onset->vowel ±100 ms | IPA head (25 symbols) |")
        L.append("|---|---|---|---|---|")
        for r in ph["per_clip"]:
            h = r.get("hit_100") or {}
            L.append(f"| vocadito_{r['id']} | {r['n_segments']} | {r['n_vowel_segments']} | "
                     f"{pct(h.get('onset_to_vowel_start'))} | `{r['ipa_head'][:70]}` |")
        L.append("")

    # ---------------- PART 2 ----------------
    L.append("## Part 2: decode post-processing sweep (no retraining)\n")
    if sw:
        hd = merged["human_dev_notes_per_file"]
        hn = sum(hd.values()) / max(1, len(hd)) if hd else None
        L.append(f"Checkpoint: `{sw['ckpt']}` epoch **{sw['ckpt_epoch']}** on {sw['device']}. "
                 f"Dev = 10 vocadito dev clips, reference = **human notesA1**; scoring through "
                 f"`v2\\a3\\train_v1c.py` decode/eval path (loaded by file, not edited). "
                 f"Quality = 60 VocalSet long_tones via `v1c\\measure\\measure_vibrato.py` front end.")
        if hn:
            L.append(f"Human A1 notes per dev file (mean): **{hn:.1f}**. Raw model output: "
                     f"{sw['sweep'][0]['dev_notes_per_file']:.1f} notes/file, so it over-splits by ~"
                     f"{sw['sweep'][0]['dev_notes_per_file']/hn:.1f}x before post-processing.\n")
        L.append("Order of operations: merge same-pitch neighbours first (<= 50 cents, "
                 "gap <= g), then drop notes shorter than the min duration.\n")
        L.append("| min dur | merge gap | COn | COnP | COnPOff | dev notes/file | LT notes/file | "
                 "LT notes/s | LT notes/s voiced | LT median note dur |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sw["sweep"]:
            L.append(f"| {r['min_dur_ms']} ms | {r['merge_gap_ms']} ms | {f4(r['COn'])} | {f4(r['COnP'])} | "
                     f"**{f4(r['COnPOff'])}** | {r['dev_notes_per_file']:.1f} | {r['lt_notes_per_file']:.1f} | "
                     f"{r['lt_notes_per_s']:.2f} | {r['lt_notes_per_s_voiced']:.2f} | "
                     f"{1000*r['lt_median_note_dur_s']:.0f} ms |")
        best = max(sw["sweep"], key=lambda r: r["COnPOff"])
        base = sw["sweep"][0]
        L.append("")
        L.append(f"- Best setting: min dur **{best['min_dur_ms']} ms**, merge gap **{best['merge_gap_ms']} ms** -> "
                 f"COnPOff {f4(best['COnPOff'])} vs {f4(base['COnPOff'])} raw "
                 f"({100*(best['COnPOff']/max(base['COnPOff'],1e-9)-1):+.0f}%), COn {f4(best['COn'])} vs "
                 f"{f4(base['COn'])}, COnP {f4(best['COnP'])} vs {f4(base['COnP'])}.")
        L.append("")

    md = "\n".join(L) + "\n"
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(f"wrote {os.path.join(OUT,'summary.md')} ({len(md)} chars) and results.json")


if __name__ == "__main__":
    main()
