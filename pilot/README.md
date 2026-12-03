# RCAEval RE1-TT snapshot replay

Run the pilot from the repository root with Python 3.12. Keep `healthy_window_calibration.py` beside the replay script.

```bash
python pilot/rcaeval_snapshot_replay.py --dataset "$RE1_TT" --out results/re1-tt-chronological-v1
python pilot/rcaeval_snapshot_replay.py --dataset "$RE1_TT" --window-s 60 --out results/re1-tt-chronological-60s
```

The input contains 125 cases with disjoint chronological groups of 62 for calibration and 63 for evaluation. Each case supplies CPU telemetry for five preselected services. Missing timestamps are omitted. Windows with insufficient samples yield unknown. Pre-injection pairs are retrospective controls. A live health oracle can strengthen their interpretation in SREGym.

All three rules use the same standardized median shift. The fixed rule uses a threshold of 3. The empirical rules use a tail cutoff of 0.10 and reference distributions pooled across services or computed separately for each service. Both empirical rules learn from the 62 calibration cases.

| Window | Rule | Pre-injection controls triggered | CPU injections detected at the target service |
|---|---|---:|---:|
| 120 s | Fixed | 3/190 | 5/5 |
| 120 s | Pooled | 18/190 | 5/5 |
| 120 s | Per service | 14/190 | 5/5 |
| 60 s | Fixed | 23/315 | 5/5 |
| 60 s | Pooled | 36/315 | 5/5 |
| 60 s | Per service | 34/315 | 5/5 |

The 120-second setting leaves 125 of 315 pre-injection comparisons unknown because the earliest window has no samples in the 25 disk injection cases. The 60-second setting covers all 315. Keep both runs in the results. The chronological test group includes only five CPU injections. These counts validate the replay and reveal a disadvantage for the empirical cutoffs in this pilot.

Each run saves `calibration.csv`, `decisions.csv`, `summary.csv`, and `run.json` under its output directory.
