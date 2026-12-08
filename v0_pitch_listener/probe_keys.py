import json
import numpy as np
import mir_eval
import mir_eval.transcription as T

print("mir_eval", mir_eval.__version__)
r = np.loadtxt(r"selftest_out\smoke_melody_ref.txt")
e = np.loadtxt(r"selftest_out\score_pyin\est_notes.txt")
s = T.evaluate(
    np.column_stack([r[:, 0], r[:, 1]]), r[:, 2],
    np.column_stack([e[:, 0], e[:, 1]]), e[:, 2],
    onset_tolerance=0.05, pitch_tolerance=50.0,
    offset_ratio=0.2, offset_min_tolerance=0.05,
)
print(type(s))
print(list(s.keys()))
for k, v in s.items():
    print(k, "->", (list(v.keys()) if hasattr(v, "keys") else v))
