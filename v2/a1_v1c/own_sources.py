"""Find Stavion's own isolated vocal audio (read-only) and write data/own_sources.json.

Candidate roots: the Ableton corpus renders (one wav per DAW track), the SDE prepared
dataset, and the DAW vocal-denoiser projects. A file counts as vocal if its name carries a
vocal token (vocal / vox / bgv / bkv / adlib / acapella) or it sits under SDE's prepared set.
Read-only on the audio. Run: py -3.12 -u own_sources.py
"""
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import soundfile as sf

PROJ = r"C:\Users\stavi\Projects\v2m\v1c"
OUT = os.path.join(PROJ, "data", "own_sources.json")

ROOTS = [r"D:\Ableton\Music\Corpus",
         r"D:\Ableton\Music\Corpus_frozen",
         r"C:\Users\stavi\Projects\Song-Data-Extractor\labels\_dataset",
         r"C:\Users\stavi\Projects\daw-vocal-denoiser",
         r"C:\Users\stavi\Projects\Daw-Vocal-Denoiser-v1c",
         r"C:\Users\stavi\Projects\Daw-Vocal-Denoiser-v1d"]

TOKENS = ("vocal", "vox", "bgv", "bkv", "adlib", "acapella", "a_capella")
SKIP = {"__pycache__", ".git", ".venv", "node_modules", "checkpoints", "runs", "third_party"}


def main():
    out = []
    seen = set()
    for root in ROOTS:
        if not os.path.isdir(root):
            print(f"[skip] {root}", flush=True)
            continue
        n = 0
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in SKIP]
            for f in fn:
                if not f.lower().endswith((".wav", ".flac")):
                    continue
                low = f.lower()
                is_prep = "_dataset" in dp.lower()
                if not (is_prep or any(t in low for t in TOKENS)):
                    continue
                p = os.path.join(dp, f)
                if p in seen:
                    continue
                try:
                    i = sf.info(p)
                    d = i.frames / i.samplerate
                except Exception:
                    continue
                if d < 5:
                    continue
                seen.add(p)
                out.append({"path": p, "dur": round(d, 2), "prepared": is_prep})
                n += 1
        print(f"{root}: {n} vocal files", flush=True)
    out.sort(key=lambda x: -x["dur"])
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    tot = sum(o["dur"] for o in out)
    print(f"\nTOTAL {len(out)} files, {tot/3600:.2f} h -> {OUT}", flush=True)
    for o in out[:25]:
        print(f"  {o['dur']:7.1f}s {o['path']}", flush=True)


if __name__ == "__main__":
    main()
