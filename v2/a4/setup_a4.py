"""Create v2\a4 by copying a3's training scaffolding (a3/a2/v1c untouched).

Copies model_v2m.py, augment_v1b.py, eval_notes.py, sanity_v1b.json; writes train_a4.py from
a3\train_v1c.py with only the PROJ / DATA / LOG / run-name constants changed.
Run: py -3.12 -u setup_a4.py
"""
import os
import shutil

A3 = r"C:\Users\stavi\Projects\v2m\v2\a3"
A4 = r"C:\Users\stavi\Projects\v2m\v2\a4"

for d in (A4, os.path.join(A4, "data"), os.path.join(A4, "data", "clips"),
          os.path.join(A4, "logs"), os.path.join(A4, "runs"), os.path.join(A4, "labelcheck")):
    os.makedirs(d, exist_ok=True)

for f in ("model_v2m.py", "augment_v1b.py", "eval_notes.py", "sanity_v1b.json"):
    dst = os.path.join(A4, f)
    if not os.path.exists(dst):
        shutil.copy2(os.path.join(A3, f), dst)
        print("copied", f)
    else:
        print("kept existing", f)

src = os.path.join(A3, "train_v1c.py")
with open(src, "r", encoding="utf-8") as fh:
    lines = fh.readlines()

out = []
for ln in lines:
    if ln.startswith('PROJ = r"C:\\Users\\stavi\\Projects\\v2m\\v2\\a3'):
        ln = 'PROJ = r"C:\\Users\\stavi\\Projects\\v2m\\v2\\a4"        # v2 attempt 4: steadier (v2) labels\n'
    elif ln.startswith("DATA = os.path.join(SRC_PROJ"):
        ln = 'DATA = os.path.join(PROJ, "data")           # a4 clips + label_stats.csv (labeller_v2)\n'
    elif 'train_a3.log' in ln:
        ln = ln.replace("train_a3.log", "train_a4.log")
    elif 'v2m_v2a3' in ln:
        ln = ln.replace("v2m_v2a3", "v2m_v2a4")
    out.append(ln)

dst = os.path.join(A4, "train_a4.py")
with open(dst, "w", encoding="utf-8") as fh:
    fh.writelines(out)
body = "".join(out)
for probe in ('v2m\\v2\\a4"', 'os.path.join(PROJ, "data")', 'train_a4.log', 'v2m_v2a4'):
    print(f"patch check {probe!r}: {'OK' if probe in body else 'MISSING'}")
print("wrote", dst, len(out), "lines")
