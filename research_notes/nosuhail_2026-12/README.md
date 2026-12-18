# Riyadh model without Suhail (2026-12-18, local only)

Recipe: v16 (`EXP=leakfix,typedfill`, 118 features) + `nosuhail` → 117 features. Trainer flags in this branch only.

## Removed
| Suhail input in v16 | Here |
|---|---|
| Suhail district×type×quarter rows 2025 Q4 – 2026 (training 2025 Q4, holdout 2026) | gone |
| `log_suhail_n_trans` feature | gone (column kept at 0 only to score the live model on the same rows) |
| Serving lag map (`district_type_lag_map`, built from Suhail-relabelled medians) | rebuilt from each run's own cells (REGA + MOJ), point in time |
| Size adjustment (fitted on Suhail deals) | off |
| Suhail-linked deed types in the test harness (`gate2_types.py`) | MOJ area rule: < 250 m² apartment, else plot_or_villa |
| Gate 1 (= Suhail 2026 deals) and the Suhail 2026 comparison | not used; replaced by MOJ 2026 Q1–Q2 cells |

Still Suhail-based in the app (not touched; needed before any deploy): conformal ranges, monitor Riyadh cases,
stale-district rule, quarterly refresh scraper, `riyadh_district_type_quarter_medians*.csv`, holdout scatter.

## Data (all open)
REGA district sales indicators to 2025 Q3 (district level stops there; 2025 Q4 / 2026 Q1 are city level only),
MOJ open deed files 2025 Q3 – 2026 Q2 (`moj_scoring/clean_moj.py`, KSA Open Data Licence), GASTAT, RCRC, OSM.
- NSa: REGA only for training (to 2025 Q3).
- NSb: + MOJ 2025 Q4 cells (area-rule types; MOJ plots include villas).
Both: CUTOFF 20261, holdout = MOJ 2026 Q1–Q2 cells (215 rows).

## Results (MedAPE %, 6 seeds, seed sd ≤ 0.6)
| Check | v16 (live) | NSa | NSb |
|---|---|---|---|
| Gate 1 legal: MOJ 2026 cells (same rows, live scored by trainer) | 23.56 / 21.28 | 21.81 | **17.95** |
| Gate 2 PIT MOJ deeds 2025 Q3 – 2026 Q1 (8,147) | 25.77 served / 25.74 raw | 25.68 | **25.00** |
|  apartments (4,024) | 23.41 / 23.74 | 23.54 | **23.11** |
|  plot or villa (4,123) | 28.73 / 27.87 | 27.84 | **26.86** |
|  2026 Q1 only (out of time for all) | 27.72 / 29.51 | 27.70 | **25.88** |
| Q2-2026 MOJ deeds (1,047) | 27.85 / 29.25 | 27.42 | **26.41** |
|  apartments | 26.09 / 27.07 | 27.40 | 26.51 |
|  plot or villa | 30.39 / 32.48 | 27.34 | **26.67** |
| REGA villa check (90 districts) | **16.9** | 18.0 | 17.6 |

Live v16 Gate 1 differs by recipe because the rows' lag inputs differ (NSa has no 2025 Q4 cells).
NSb trains on the 2025 Q4 MOJ deeds that are also in Gate 2 (v16 trains on Suhail's copies of the same quarter);
2026 Q1 and Q2-2026 are out of time for every model.

Files: `train_runs.sh`, `score_pit.py`, `villa_check.py`, `summarize.py`, `*_pit.csv` (per deed), `*_summary.txt`, `logs/`.

## v17 wired in (branch riyadh-v17-nosuhail, 2026-12-18, local only)

Shipped model = NSb seed 42, retrained with the Suhail code removed from the trainer
(`models/candidates/v17_repro`: holdout predictions identical to `ns_NSb_s42`). Through the real app
(point in time, MOJ deeds, district_ok):

| Check | v16 | v17 (s42, as served) | NSb 6-seed mean (research harness) |
|---|---|---|---|
| Legal holdout, MOJ 2026 cells (215 rows) | 21.28 | 17.51 | 17.95 |
| Gate 2 PIT, 8,147 deeds | 25.77 | 25.48 (raw 25.21) | 25.00 |
| Q2-2026, 1,047 deeds | 27.85 | 24.64 (size fit on Q1 only; raw 26.53) | 26.41 |
| REGA 2025 villas, 90 districts | 16.9 | 15.4 | 17.6 |

Ranges (fit on 2026 Q1, test Q2): 84.2% coverage, median half-width ±68%.
Full Suhail inventory and what replaced each piece: docs/LEARNING_LEDGER.md L-41 and the commit message.
