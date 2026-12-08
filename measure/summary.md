# V2M v1b on extra vocals: vibrato vs straight (label-free)

- Run 2026-12-07 16:48, 8.0 min on cuda:0.
- Model: v1b/runs/v2m_v1b `C:\Users\stavi\Projects\v2m\v1b\runs\v2m_v1b\ckpt\best.pt`, epoch 44, best dev COnPOff 0.09139678566282679 (v1b, not v1c).
- Every number is AGREEMENT with the two-tracker consensus (librosa pyin + yin, 30 cents, `v1c/labeller.py`) or a label-free sanity check. No ground truth is used, so these are not accuracy figures.
- VocalSet: first 20 s per file, up to 60 files per group, round-robin across singers. Own: first 60 s per song.

## Per group

| group | files | voiced-s | frame agree | %<=50c | %<=100c | octave err | notes/s voiced | med note dur s | COn | COnP | COnPOff | vib extent c (med) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scales_vibrato | 60 | 8.6 | 0.801 | 0.593 | 0.729 | 0.111 | 5.87 | 0.06 | 0.284 | 0.181 | 0.101 | 118 |
| scales_straight | 60 | 9.1 | 0.937 | 0.798 | 0.853 | 0.125 | 6.00 | 0.08 | 0.178 | 0.135 | 0.045 | 24 |
| arpeggios_vibrato | 60 | 6.2 | 0.770 | 0.605 | 0.772 | 0.038 | 7.11 | 0.06 | 0.299 | 0.211 | 0.134 | 144 |
| arpeggios_straight | 60 | 7.0 | 0.943 | 0.857 | 0.904 | 0.055 | 5.45 | 0.09 | 0.187 | 0.134 | 0.037 | 23 |
| excerpts_vibrato | 59 | 15.3 | 0.841 | 0.609 | 0.783 | 0.089 | 4.73 | 0.06 | 0.264 | 0.178 | 0.109 | 141 |
| excerpts_straight | 60 | 16.1 | 0.913 | 0.810 | 0.874 | 0.091 | 5.66 | 0.08 | 0.130 | 0.093 | 0.027 | 37 |
| long_tones | 60 | 7.3 | 0.836 | 0.471 | 0.553 | 0.206 | 3.69 | 0.06 | 0.200 | 0.103 | 0.073 | 142 |
| own_lead | 15 | 33.9 | 0.900 | 0.821 | 0.917 | 0.002 | 4.70 | 0.07 | 0.155 | 0.108 | 0.033 | 98 |

F1 columns are model notes versus `labeller.segment()` pseudo-notes (agreement, macro mean over files, mir_eval COn 50 ms / COnP 50 c / COnPOff offset_ratio 0.2).

## long_tones: notes per file (a steady held note should be about 1)

- files 60, notes/file mean 24.57, median 24.0, 100.0% of files with >=3 notes (over-splitting).

| technique | files | notes/file mean | % files >=3 notes |
|---|---|---|---|
| forte | 60 | 24.57 | 100.0 |

## Key comparison: vibrato vs straight

- scales_vibrato vs scales_straight: notes/s voiced 5.87 vs 6.00; %<=50c 0.593 vs 0.798; median note 0.06 s vs 0.08 s.
- arpeggios_vibrato vs arpeggios_straight: notes/s voiced 7.11 vs 5.45; %<=50c 0.605 vs 0.857; median note 0.06 s vs 0.09 s.
- excerpts_vibrato vs excerpts_straight: notes/s voiced 4.73 vs 5.66; %<=50c 0.609 vs 0.810; median note 0.06 s vs 0.08 s.
- Pooled, consensus vibrato extent >100 c (179 files): 5.19 notes/s voiced, %<=50c 0.572; extent <40 c (139 files): 5.95 notes/s voiced, %<=50c 0.779.
- long_tones only, extent >100 c: 22.09 notes/file; extent <40 c: 47.00 notes/file.
