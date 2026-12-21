# Jeddah Stack v1: local launch build (2026-12-19)

Not deployed. Branch `jeddah-launch-2026-12` (local, off main 4c48fe8).

## Why Jeddah and not a Riyadh v19
Riyadh has no new open data:
- MOJ 2026 Q3 has 1 Riyadh deed, because Riyadh moved to the Real Estate Registry. No Q4 file yet.
- REGA's open-data list was last updated 2026-06-23. The newest Riyadh sales indicators are 2024 Q4 on the portal and 2025 Q3 in training.
- rei.rega.gov.sa shows 2026 Q3, but it needs a login and has no open licence.

## Recipe
- Prototype v10 "typed": the v10 features minus `dlag4`, `dlag4_n` and `city_all_lag1` (15 features).
- Price-free type labeller with the REGA prior. Stack: LightGBM + XGBoost + CatBoost, Ridge meta, GroupKFold by district.
- Trained on 89,823 MOJ deeds, 2021 Q1 – 2026 Q3, seed 42. OOF MedAPE 15.25%.
- Inputs: MOJ deeds and REGA indicators (KSA Open Data License), plus OSM district polygons (ODbL). No Suhail, Aqar, Haraj, Bayut or xMap.

## Checks: 6 seeds (42, 7, 2026, 1, 2, 3), MedAPE %

Every deed counts (L-45, 2026-12-22): the cleaner's 1.5×IQR price filter is computed per district × year on a set that holds the test deeds, so it now applies to training only. "Served, all deeds" is the headline; "served, clean deeds" is the old figure.

| Split | Segment | n (all / clean) | training-style (clean) | served, clean deeds | **served, all deeds** | baseline, all deeds |
|---|---|---|---|---|---|---|
| C 2026 Q2–Q3 (train ≤ 2026 Q1) | all | 7,594 / 7,101 | 13.96 ± 0.07 | 14.04 ± 0.10 | **15.33** ± 0.07 | 16.14 |
| C | apartments | 4,265 / 4,050 | 12.36 | 12.53 | **13.32** | 13.51 |
| C | plots | 3,329 / 3,051 | 16.71 | 16.76 | **19.06** | 21.97 |
| B 2026 Q1 (train ≤ 2025 Q4) | all | 3,894 / 3,610 | 13.24 | 13.15 | **14.48** | 15.81 |
| B | apartments | 2,176 / 2,062 | 12.00 | 11.86 | **12.61** | 13.20 |
| B | plots | 1,718 / 1,548 | 15.40 | 15.33 | **17.98** | 20.97 |

- Baseline: the district × type price of the last 4 quarters (≥ 3 deeds), else the city's type price last quarter, × area, on the same deeds.

- "Served-style" means the features are rebuilt the way the API builds them (`models/jeddah.feature_row`), from earlier quarters only. The known skew (rel_area and log_n_dq use the deed's own quarter in training) costs +0.08 pt on C and −0.09 pt on B.
- Split C types come from the labeller, not the deed. MOJ shows types only in 2023 Q1, so villas are filed with plots and are not offered.

## Ranges and confidence labels
- 80% ranges per type × evidence bucket. "Fresh" means the type has a ≥ 3-deed cell last quarter and ≥ 10 deeds in 4 quarters; anything else is "thin".
- The ranges are fitted on served-style C residuals of every deed (seed 42, outliers kept, L-45). A bucket with fewer than 100 residuals uses its type's (apartment thin had 53). Fitted on 2026 Q2 and counted on Q3: 81.6% coverage (3,287 deeds), median ±34.7%. Before L-45 (clean deeds only): 81.4%, ±29.5%.
- Label check, MedAPE on C, every deed (L-45; label from the range width, UI cut-offs 0.61 / 1.05):

| Bucket | Label | MedAPE | n |
|---|---|---|---|
| apartment fresh | high | 13.3 | 4,208 |
| apartment thin (type's range) | high | 16.0 | 57 |
| plot fresh | medium | 18.9 | 3,220 |
| plot thin | low | 30.2 | 109 |

## Deploy (not done)
1. Upload `models/jeddah_stack.pkl` to thaman-models.
2. Add it to `download_models.py` FILES.
3. Set HUB_REVISION and run `scripts/deploy/hub_manifest.py`.
4. Run the tests, then push and deploy.

Without the pickle, `/api/jeddah/meta` still answers, but predictions return 503 and `tests/test_jeddah.py` is skipped.

## Rebuild
`JEDDAH_PROTO=<prototype dir> python training/train_jeddah_stack.py check`, then `... fit`. This needs the prototype's raw/ (gitignored, in thaman-dataplan-wt).
