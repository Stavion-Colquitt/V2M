# Data and licences

Nothing here is redistributed. Each dataset is obtained from its own source.

| Dataset | Used for | Licence |
| --- | --- | --- |
| vocadito (40 solo vocal clips, 14.2 min, human notes) | training (30 clips) and dev (10 clips, track_id mod 4 = 0) | CC BY 4.0 |
| MoisesDB (vocal stems) | extra training stems with tracker-made labels | CC BY-NC-SA 4.0, non-commercial |
| VocalSet (10.1 h, 20 singers) | measurement only (vibrato, straight, long tones) | CC BY 4.0 |
| Author's own vocal stems | extra training stems, tracker-made labels | private, not shared |

Pseudo-labels: two independent trackers (pYIN and YIN) must agree within 30 cents; notes are built only from agreeing frames. On vocadito the tracker notes match human notes 84.3 percent of the time at 30 cents. This checks pitch values, not note boundaries.

Model weights are not published. Weights trained on MoisesDB inherit its non-commercial terms, so check licences before releasing any.
