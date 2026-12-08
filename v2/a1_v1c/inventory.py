"""V2M v1c inventory: find isolated singing/vocal audio on this PC.

Read-only walk. Writes only under v2m\v1c\data.
Reports per root: file count, audio hours, extensions, annotation files, vocal-hinted files.
Run: py -3.12 -u inventory.py
"""
import json
import os
import sys
from collections import defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import soundfile as sf

PROJ = r"C:\Users\stavi\Projects\v2m\v1c"
OUT_DIR = os.path.join(PROJ, "data")

ROOTS = [
    (r"D:\Datasets\vocadito", "vocadito"),
    (r"D:\Datasets\medleyvox", "medleyvox"),
    (r"D:\Datasets\moisesdb", "moisesdb"),
    (r"D:\Datasets\voicebank-demand", "voicebank-demand"),
    (r"D:\Datasets\cambridge-mt", "cambridge-mt"),
    (r"C:\Users\stavi\Projects\Song-Data-Extractor", "sde"),
    (r"C:\Users\stavi\Projects\daw-vocal-denoiser", "daw-vocal-denoiser"),
    (r"C:\Users\stavi\Projects\Daw-Vocal-Denoiser-v1b", "daw-denoiser-v1b"),
    (r"C:\Users\stavi\Projects\Daw-Vocal-Denoiser-v1c", "daw-denoiser-v1c"),
    (r"C:\Users\stavi\Projects\Daw-Vocal-Denoiser-v1d", "daw-denoiser-v1d"),
    (r"C:\Users\stavi\Projects\daw-merge", "daw-merge"),
    (r"C:\Users\stavi\Projects\daw-models", "daw-models"),
    (r"C:\Users\stavi\Projects\daw-runs", "daw-runs"),
    (r"C:\Users\stavi\Projects\backing-vocalist", "backing-vocalist"),
    (r"C:\Users\stavi\Projects\audio-ml-pipeline", "audio-ml-pipeline"),
    (r"C:\Users\stavi\Projects\audio-ml-pipeline-v2", "audio-ml-pipeline-v2"),
    (r"C:\Users\stavi\Projects\audio-ml-pipeline-v3", "audio-ml-pipeline-v3"),
    (r"C:\Users\stavi\Projects\StavionDenoiser", "stavion-denoiser"),
    (r"C:\Users\stavi\Projects\datasets", "projects-datasets"),
    (r"D:\Ableton", "ableton"),
]

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff", ".wv"}
ANNOT_EXT = {".mid", ".midi", ".csv", ".lab", ".json", ".txt"}
SKIP_DIRS = {"__pycache__", ".git", ".venv", ".venv-fa", "node_modules", "third_party",
             "__MACOSX", ".hf_cache", "site-packages", "Lib", "Scripts"}
VOCAL_HINTS = ("vocal", "voice", "vox", "lead", "bgv", "bkv", "sing", "acapella", "stem")


def dur_of(path):
    try:
        i = sf.info(path)
        if i.frames and i.samplerate:
            return float(i.frames) / float(i.samplerate)
    except Exception:
        pass
    return 0.0


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    entries = []
    summary = {}
    for root, tag in ROOTS:
        if not os.path.isdir(root):
            summary[tag] = {"root": root, "exists": False}
            print(f"[skip] {tag}: {root} not found", flush=True)
            continue
        n_audio = 0
        n_annot = 0
        hours = 0.0
        n_vocal = 0
        vocal_hours = 0.0
        exts = defaultdict(int)
        dir_hours = defaultdict(float)
        sub_vocal_hours = defaultdict(float)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".venv")]
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                full = os.path.join(dirpath, fn)
                if ext in ANNOT_EXT:
                    n_annot += 1
                if ext not in AUDIO_EXT:
                    continue
                d = dur_of(full)
                n_audio += 1
                hours += d
                exts[ext] += 1
                rel = os.path.relpath(dirpath, root)
                top = rel.split(os.sep)[0] if rel != "." else "."
                dir_hours[top] += d
                lowname = full.lower()
                if any(h in lowname for h in VOCAL_HINTS):
                    n_vocal += 1
                    vocal_hours += d
                    sub_vocal_hours[rel] += d
                entries.append({"root": tag, "path": full, "dur": round(d, 2),
                                "vocal_hint": bool(any(h in lowname for h in VOCAL_HINTS))})
        summary[tag] = {
            "root": root, "exists": True, "audio_files": n_audio, "hours": round(hours, 2),
            "annot_files": n_annot, "vocal_hint_files": n_vocal,
            "vocal_hint_hours": round(vocal_hours, 2),
            "exts": dict(exts),
            "top_dirs_hours": {k: round(v, 2) for k, v in
                               sorted(dir_hours.items(), key=lambda kv: -kv[1])[:8]},
            "top_vocal_dirs": {k: round(v, 2) for k, v in
                               sorted(sub_vocal_hours.items(), key=lambda kv: -kv[1])[:12]},
        }
        print(f"{tag:22s} audio {n_audio:6d} files {hours:8.2f} h  annot {n_annot:6d}  "
              f"vocal-hint {n_vocal:5d} files {vocal_hours:8.2f} h", flush=True)
        if sub_vocal_hours:
            for k, v in sorted(sub_vocal_hours.items(), key=lambda kv: -kv[1])[:4]:
                print(f"      vocal: {k} -> {v/60:.1f} min", flush=True)

    with open(os.path.join(OUT_DIR, "inventory.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "files": entries}, fh, indent=1)
    tot_h = sum(s.get("hours", 0) for s in summary.values())
    tot_v = sum(s.get("vocal_hint_hours", 0) for s in summary.values())
    print(f"\nTOTAL audio {tot_h:.2f} h, vocal-hinted {tot_v:.2f} h -> {OUT_DIR}\\inventory.json",
          flush=True)


if __name__ == "__main__":
    main()
