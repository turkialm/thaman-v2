# Riyadh v18 + time-adjusted district price (open data only), 2026-12-21: rejected, v18 stays

Rerun of the v17 timeadj experiment (results_v17/RESULTS.md) on the live v18 recipe.
Data: MOJ open deeds 2020–2026 Q2 (324,727 deeds, no other source) + REGA district × type sales indicators.
No Suhail, Aqar, Bayut, Haraj or xMap rows anywhere. Leakage check (07): none in 8 quarters 2023 Q4 – 2026 Q4.
Trainer: EXP=leakfix,typedfill,mojext,reifix,typedtmpl (= v18) + timeadj (a) / + timeadj,timeadjstale3 (b),
CUTOFF=20261, seeds 42, 7, 2026. v18 baseline = models/candidates/repi_v18_s* (seed 42 = live v18).
Candidates: models/candidates/ta18_{A,B}_s{42,7,2026} (local, not deployed).
Deed scores: 08_score_pit_timeadj.py through the app, lag map rebuilt before each quarter, raw model
(size adjustment and GASTAT roll-forward off; size refit per run in 13). Check: v18 s42 Q2 raw 22.95 = documented.

MedAPE %, mean of 3 seeds.

| check | v18 | (a) timeadj | (b) timeadj + stale lag swap |
|---|---|---|---|
| G1 holdout 2026 Q1–Q2 (215) | **15.63** | 15.57 | 15.59 |
| G1 per seed 42 / 7 / 2026 | 15.61 / 14.73 / 16.56 | 15.90 / 14.59 / 16.21 | 15.67 / 15.41 / 15.68 |
| G2 PIT deeds 2025 Q3 – 2026 Q1 (8,147) | 22.30 | 22.55 | **21.47** |
| G2 apartments / plots | 21.39 / 23.19 | 22.29 / 22.82 | 21.95 / 20.96 |
| G2 stale cells (2,175) | 32.59 | 31.68 | 27.13 |
| Q2-2026 deeds (1,047), fully out of time | 22.35 | 22.16 | 22.33 |
| Q2 apartments / plots | 23.26 / 21.17 | 24.56 / 19.52 | 24.24 / 20.92 |

Verdict (rule: accept only if both the holdout and the MOJ deeds improve, holdout gain larger than the seed spread):
- (a): holdout −0.06 pt (seed spread ~0.9), deeds worse (+0.25). Reject.
- (b): holdout −0.04 pt, worse on 2 of 3 seeds. Deeds better on all 3 seeds (−0.83), almost all from plots in stale
  districts (31.8 → 22.7), as in the v17 run; it does not carry to Q2 2026 (22.35 → 22.33, apartments worse 23.3 → 24.2).
  Reject.
Nothing adopted. Scripts: 11_train_v18_timeadj.sh, 12_pit_v18.sh, 13_eval_v18_timeadj.py (+ 08 handles v18 serving).

## Review checks (2026-12-21, requested after the run)
1. Seed noise: v18 holdout over seeds 42 / 7 / 2026 = 15.61 / 14.73 / 16.56: SD 0.92, range 1.83 pt. The gains
   (a −0.06, b −0.04) are far inside it; no holdout gain.
2. Villas: the table has apt 2,450, plot 4,283, villa 1,622, bldg 1,622 rows. Villa/bldg values come from REGA
   "built" cells only (905 cells, last 2025 Q3); MOJ gives apartments and plots only. Training fill: apt 80%, plot
   71%, villa 29%, bldg 31%. REGA villa check (90 districts, 2025), MedAPE % seeds 42 / 7 / 2026:
   v18 15.64 / 15.12 / 15.76 (mean 15.51), (a) 14.62 / 15.69 / 14.79 (15.03), (b) 11.23 / 11.48 / 11.36 (11.36).
   (b)'s gain is circular: REGA 2025 villa indicators are both its villa evidence and the check (results_v17 caveat).
3. Fill rate by year: 2018–19 0% (MOJ starts 2020), 2020 46%, 2021–23 60–61%, 2024 90%, 2025 96%, 2026 holdout 89%.
   The 60% vs 89% gap is the 2018–2023 rows; recent training rows match the holdout. Missing → 0 (trainer
   fillna(0), serving the same), so the model can read 0 as "no evidence"; this does not change the verdict.
4. reifix: line 474 applies the fix; line 874 only writes rei_clean into meta. Branch code with the timeadj flags
   off, seed 42 (models/candidates/v18check_branch_s42): holdout 15.61%, OOF 8.73%, max |holdout pred diff| vs
   repi_v18_s42 = 0.0. Baseline and candidates share the code path.
5. Documented numbers (CLAUDE.md, v18): "Through the app (seed 42): Q2-2026 served 22.20, raw 22.95" = this run's
   v18 s42 raw 22.95. 22.26 is the 6-seed mean of the served-style check (v17_fixes RESULTS.md), not seed 42.
   Here 3-seed v18 Q2 (size refit on Q1, eval 13) = 22.35.
6. G2 in-sample share: a deed's own district x type x quarter cell is a training row for 2,073 of 2,683 deeds in
   2025 Q4 (mojext MOJ cells) and 1,679 of 3,610 in 2025 Q3 (REGA cells, same registry), 0 of 1,854 in 2026 Q1.
   G2 by quarter (3-seed mean, v18 / a / b): 2025 Q3–Q4 (6,293) 21.97 / 22.33 / 21.02; 2026 Q1 (1,854)
   23.81 / 23.22 / 23.08. (b) per seed on Q3–Q4: 21.14 / 20.79 / 21.15 vs v18 21.88 / 22.15 / 21.88.
   So part of (b)'s G2 gain is in-sample; out of sample it is −0.73 on 2026 Q1 and ~0 on 2026 Q2.
7. Holdout filter: MOJ 2026 Q1–Q2 = 3,150 deeds → 416 district x type x quarter cells; ≥ 3 deeds per cell 259;
   price band 500–50,000 SAR/m² 258; district must exist in the feature table (inner join) 215. The 215 cells
   carry 2,451 deeds (78%) in 86 of 137 districts; apartments 51% of holdout deeds vs 52% of all deeds. It scores
   cell medians, not single deeds, which is why it reads ~15–16% while single deeds read ~22%.
8. Q2-2026 per seed (v18 / a): all 22.20 / 22.29 (42), 22.51 / 22.10 (7), 22.34 / 22.08 (2026): −0.19 mean,
   v18 range 0.31. Plots: (a) better on every seed (19.41–19.66 vs 20.77–21.58, −1.65); apartments worse on
   every seed (23.99–24.98 vs 22.93–23.53, +1.30). Net flat; the plot gain is real, the apartment loss too.
   Possible follow-up (not run): time-adjusted feature for plots only.
9. Training rows (v18 recipe, 7,518 incl. 215 holdout): 2018 609, 2019 684, 2020 761, 2021 891, 2022 971, 2023 748,
   2024 1,129, 2025 1,510, 2026 215. 2018–2023: features_riyadh_v2.csv from data/raw/quarter_report SI.xlsx (Saudi
   Open Data district x type quarterly deed aggregates: deed_counts, RealEstatePrice_SUM, Meter_Price_W_Avg_IQR;
   docs/DATA_CATALOG.md R1). 2024–2025 Q3: REGA "Sales transaction indicators in Riyadh" CSVs (riyadh_typed_aggregates
   .csv, source column = REGA file names). 2025 Q4 + 2026: MOJ open deeds (riyadh_moj_deeds.csv). The trainer reads no
   Suhail / Aqar / Haraj / Bayut / xMap file; the 117 features have no listing column. Local copies of Suhail files
   still sit in data/new_data_2026-12-09/riyadh/ (gitignored, unused by v17/v18).
10. OOF 8.73% vs holdout 15.61%: CV is 5-fold GroupKFold by district (random in time, not time-based). Main cause:
   district_encoded / district_type_encoded are target encodings computed once on the whole pre-cutoff work set
   (scripts/data_riyadh/riyadh_feature_engineering.py ~l.852), not inside folds; district_encoded is constant per
   district and correlates 0.95 with the district's own mean log price. A held-out fold's district carries its own
   target mean → OOF is optimistic. Lags use earlier quarters only (q-1, q-2). OOF by year 6.8–10.5%. Gates use the
   time holdout and PIT deeds, so the verdicts stand, but OOF should not be quoted as accuracy. Fix (not done):
   in-fold encodings for CV reporting.
11. timeadj villa = bldg: identical values in all 1,622 district-quarter rows (REGA "built" cells mix villas and
   buildings; 04 maps built → villa and bldg).
