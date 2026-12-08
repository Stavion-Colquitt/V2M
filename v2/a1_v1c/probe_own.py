import json, traceback
import numpy as np, soundfile as sf, librosa
import labeller as L

own = json.load(open("data/own_sources.json", encoding="utf-8"))
seens = set()
pick = None
for it in own:
    p = it["path"]
    pl = p.lower()
    if "_deleted" in pl or "\\extras\\" in pl or "_old_" in pl:
        continue
    b = pl.split("\\")[-1]
    if b in seens:
        continue
    seens.add(b)
    pick = p
    break
print("probe:", pick)
y, sr = sf.read(pick, dtype="float32", always_2d=False)
print("raw", y.shape, sr)
if y.ndim > 1:
    y = y.mean(axis=1)
lim = 150 * sr
if len(y) > lim:
    mid = (len(y) - lim) // 2
    y = y[mid:mid + lim]
print("after trim", len(y), "->", len(y) / sr, "s")
if sr != L.SR:
    y = librosa.resample(y, orig_sr=sr, target_sr=L.SR, res_type="soxr_hq")
print("after resample", len(y), "mel T", 1 + len(y) // L.HOP)
try:
    f0, kept, st = L.track(y, 30.0)
    print("track ok", len(f0), len(kept), st)
    n_f = min(len(f0), len(kept))
    notes, ons, offs = L.segment(f0[:n_f], kept[:n_f], 30.0)
    print("segment ok", len(notes), notes[:3])
except Exception:
    traceback.print_exc()
