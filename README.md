# V2M: Vocals-to-MIDI

A small, causal CNN (2.08 M parameters) that turns a solo vocal recording into MIDI note events (onset, offset, pitch). It trains in minutes on one consumer GPU (RTX 4060, under 0.4 GB VRAM). This repository is the experiment series behind it: one controlled change per version, a fixed human-labelled dev set, fixed seeds, and the failures reported alongside the wins.

Status: research code and results, December 2026. No weights are published here (see DATA.md).

## Headline results

Note-level F1 on the 10 vocadito dev clips scored against human annotator A1 (mir_eval: onset within 50 ms, pitch within 50 cents; COnPOff also needs the offset within 20 percent of the note length, minimum 50 ms). The human ceiling (annotator A2 scored against A1) is COn 0.850, COnP 0.777, COnPOff 0.704.

| Version | What changed | COn | COnP | COnPOff |
| --- | --- | --- | --- | --- |
| v1 | small causal CNN, vocadito only | 0.340 | 0.189 | 0.090 |
| v1b | + reverb, codec, EQ and bleed augmentation | 0.336 | 0.271 | 0.103 |
| v2 attempt 3, vocadito only (3 seeds) | corrected dev scorer | n/a | 0.245 | 0.103 |
| v2 attempt 3, + MoisesDB (3 seeds) | tracker-labelled stems | n/a | 0.272 | 0.107 |
| v2 attempt 4, vocadito only (3 seeds) | new steadier labeller | 0.381 | 0.241 | 0.105 |
| v2 attempt 4, + MoisesDB (3 seeds) | new labeller + stems | 0.418 | 0.279 | 0.109 |
| v1b + decode merge | merge same-pitch notes within 80 ms, no retraining | 0.400 | 0.322 | 0.185 |

v1 and v1b are best-epoch scores on 10 noisy dev clips, so they are optimistic. Differences under about 0.01 are not decisions.

## What the series found

1. The model chops notes into fragments: about 25 notes per held long tone (correct is about 1) and 71.5 notes per dev file against 46.6 in the human labels. Straight tones split worse than vibrato tones, so vibrato is not the cause.
2. A decode-time merge (same pitch within 50 cents, gap up to 80 ms) lifts COnPOff from 0.103 to 0.185 with no retraining. A minimum note length of 100 ms or more hurts.
3. More data helps only if it is good: MoisesDB stems with tracker-made labels add about 0.02 to the mean score; 4 of the author's own stems add nothing.
4. The new labeller (smoothing, merging, 100 ms minimum) matched the human notes worse than the old one (COnPOff 0.260 against 0.314 on 40 vocadito clips) and did not change training results beyond seed noise. The tracker labels already have too few, too long notes; the model writes too many. The over-splitting comes from the model's output, not the labels.
5. For lyrics-conditioned V3: Whisper word boundaries land on note onsets less often than chance (16.2 percent within 50 ms against 33.3 percent chance). A phoneme recogniser's vowel starts do much better (49.7 percent against 21.8 percent chance).

## Corrections worth knowing about

v2 attempts 1 and 2 scored the dev clips against tracker-made notes instead of the human notes, so their scores are not comparable. Attempt 3 fixed the scorer and reproduced v1b's logged scores exactly (COnP 0.2709, COnPOff 0.1028) before any new training.

## Layout

| Folder | Contents |
| --- | --- |
| `v0_pitch_listener/` | YIN-based pitch tracking with rule segmentation, and the offline note scorer |
| `v1/`, `v1b/` | the small CNN, training and scoring; v1b adds augmentation |
| `v2/a1_v1c` | first tracker-label labeller and training (dev scored on tracker notes) |
| `v2/a2`, `a3`, `a4` | ablations: a3 fixes the scorer, a4 adds the new labeller |
| `measure/` | vibrato versus straight and long-tone measurement on VocalSet and own vocals |
| `v3_step0/` | Whisper and phoneme timing check, and the decode post-processing sweep |

Scripts are PowerShell and Python 3.12 (torch). mir_eval 0.8.2 is run from Python 3.14. Several scripts hard-code the author's Windows paths and need editing to run elsewhere. Datasets, audio, features and checkpoints are not in this repository.

See DATA.md for datasets and licences.
