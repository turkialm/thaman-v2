# Riyadh v17 + time-adjusted district price (open data only), 2026-12-18 — rejected, nothing adopted

Data: MOJ open deeds 2020–2026 Q2 + REGA district × type sales indicators. No Suhail rows, no Suhail offset, no xMap.
Labeller (02): apartment vs not, trained on MOJ's own 2023 labels (held-out 2023 Q3: 97.1%; area rule 92.7%);
non-apartments stay "plot" (no open villa labels), villa/building evidence from REGA only.
Offsets (03): REGA = reference, MOJ − REGA fitted on quarters < 2026 Q1 (plot +0.112, apartment −0.028).
Leakage check (07): no leakage in 9 quarters 2023 Q4 – 2026 Q4.
Trainer: EXP=leakfix,typedfill,mojext (= v17; flags off reproduces v17 exactly) + timeadj (a) / + timeadj,timeadjstale3 (b).
(b): lag1 := time-adjusted price where the district × type cell is ≥ 3 quarters old or absent, in training and serving.

MedAPE %, mean of 6 seeds (42, 7, 2026, 1, 2, 3); stale = cell ≥ 3 quarters old or absent.

| check | v17 | (a) timeadj | (b) timeadj + stale fill |
|---|---|---|---|
| G1 holdout, all (215) | 17.95 | 18.24 | 16.93 |
| G1 apartments / plots | 16.99 / 19.07 | 17.28 / 19.31 | 16.12 / 17.66 |
| G1 fresh / stale (196 / 19) | 17.14 / 28.09 | 17.75 / 22.67 | 16.82 / 19.40 |
| G2 PIT MOJ, all (8,147) | 25.35 | 25.80 | 24.67 |
| G2 apartments fresh / stale | 19.37 / 35.26 | 20.64 / 35.29 | 20.75 / 34.78 |
| G2 plots fresh / stale | 23.42 / 47.78 | 23.74 / 47.44 | 23.14 / 31.17 |
| Q2-2026 deeds, all (1,047) | **24.93** | 26.52 | 26.09 |
| Q2 apartments fresh / stale | 25.13 / 22.68 | 26.47 / 23.04 | 26.10 / 22.88 |
| Q2 plots fresh / stale | 23.00 / 33.24 | 26.32 / 32.05 | 25.98 / 33.73 |
| REGA villas (90 districts) | 17.60 | 17.03 | 15.77 (circular: REGA is also the villa evidence) |

Q2 2026 is the only check fully out of time for every input (v17 trained on cells to 2025 Q4; the offsets used 2025).
(b) is worse than v17 on Q2 on all 6 seeds (25.66–26.65 vs 24.27–25.50). Its G2 gain is plots in stale
districts (47.8 → 31.2), which does not repeat on Q2 (33.2 → 33.7). Verdict: reject (a) and (b); v17 stays.

Scripts: scripts/01–04, 07 (rebuilt as above), 08_score_pit_timeadj.py, 09_villa_check_timeadj.py, 10_eval_v17_timeadj.py.
