# Riyadh v18 + time-adjusted district price, residential plots only (2026-12-21)

Recipe: v18 (`leakfix,typedfill,mojext,reifix,typedtmpl`, CUTOFF 20261) + `timeadj,timeadjplots`: the 7 time-adjusted
features (MOJ deeds + REGA only, no Suhail) are filled for plot rows only; apartments, villas and buildings get them
missing (0), at training and at point-in-time scoring (`PLOTS_ONLY=1` in 08). Leakage check (07, quarters
2023 Q4 – 2026 Q4): no leakage. Fill rate 31.6% of rows (train 31.1%, holdout 47.9%). Candidates
`models/candidates/ta18_P_s{42,7,2026}`; baseline `repi_v18_s*` (seed 42 = live v18). Run: `14_run_v18_ta_plots.sh`,
eval: `15_eval_v18_ta_plots.py` (per-seed table `eval_v18_ta_plots.csv`). 2025 Q3–Q4 deeds not used (in training).

MedAPE %, 3-seed mean; diff = paired per seed (new − v18), negative = better.

| Gate | rows | v18 | v18 SD | plots-ta | diff | s42 / s7 / s2026 |
|---|---|---|---|---|---|---|
| G1 holdout cells, all | 215 | 15.63 | 0.92 | 14.49 | −1.14 | −1.11 / −0.25 / −2.08 |
| G1 apartments | 112 | 15.42 | 0.91 | 14.89 | −0.53 | −0.83 / +0.76 / −1.51 |
| G1 plots | 103 | 16.02 | 0.89 | 14.31 | −1.71 | −1.65 / −0.91 / −2.57 |
| Deeds 2026 Q1–Q2 served, all | 2,901 | 23.22 | 0.11 | 22.70 | −0.51 | −0.22 / −0.75 / −0.57 |
| apartments | 1,528 | 24.58 | 0.07 | 24.85 | +0.27 | +0.48 / +0.34 / −0.01 |
| plots | 1,373 | 22.05 | 0.40 | 20.64 | −1.41 | −1.73 / −1.20 / −1.28 |
| Q1 2026 deeds raw, all | 1,854 | 24.43 | 0.26 | 23.39 | −1.04 | −1.24 / −1.22 / −0.67 |
| apartments | 951 | 27.28 | 0.35 | 27.00 | −0.28 | +0.36 / −0.51 / −0.68 |
| plots | 903 | 21.31 | 0.68 | 20.17 | −1.14 | −1.81 / −0.55 / −1.06 |
| Q2 2026 deeds served (size fit Q1), all | 1,047 | 22.35 | 0.16 | 21.40 | −0.94 | −0.62 / −1.43 / −0.78 |
| apartments | 577 | 23.26 | 0.30 | 23.38 | +0.12 | +0.38 / +0.15 / −0.18 |
| plots | 470 | 21.17 | 0.40 | 19.01 | −2.16 | −2.44 / −2.37 / −1.66 |

Plots: better on every gate and every seed, by 1.1–2.2 points (more than the seed SD, 0.4–0.9).
Apartments: the model is shared, so apartment scores move although their features do not: G1 −0.53, Q1 −0.28,
Q2 +0.12, served deeds +0.27 (2 of 3 seeds worse, beyond that gate's seed SD 0.07). Not a clear gain; slightly worse
on served deeds.

Type routing (plots priced by the plots-ta model, apartments by v18; apartments identical to v18 by construction),
3-seed means: G1 14.69 (v18 15.63), deeds 2026 Q1–Q2 served 22.47 (23.22), Q1 raw 23.45 (24.43), Q2 served 21.14
(22.35).

Verdict: plots pass; apartments do not strictly pass ("must not get worse") on served deeds. Two ways forward, both
need the user's decision: adopt as is (apartments +0.27 on served deeds, −0.28/−0.53 on Q1/G1), or serve plots from
this model and apartments from v18 (two stacks). Nothing deployed.

## Hybrid prepared (2026-12-21, branch riyadh-hybrid-plots)

The user chose the hybrid. Serving seed 42: the project's serving seed (live v18 = seed 42), fixed before these
results; its plot gains (G1 −1.65, deeds −1.73, Q2 −2.44) sit inside the 3-seed range, not the best draw (seed 2026
on G1). Through the app (`score_riyadh_deals_pit.py`, lag map rebuilt before each quarter): apartments identical to
v18 served today on all 4,601 district_ok deeds; plots equal the offline P_s42 scores (max 3.4e-4, the GASTAT
roll-forward that 08 turns off). Serving fits refit on the hybrid scores: size adjustment (Q2 fit on Q1: 23.08 → 21.08;
apartments 26.3 → 22.9, plots 20.3 → 19.1), ranges (Q2 coverage 84.1%, median ±55.1%), district error table (46 districts).

| Riyadh, seed 42 | v18 | hybrid |
|---|---|---|
| Holdout cells, 215 (all / apt / plot) | 15.61 / 15.16 / 16.39 (R² 0.7752) | 14.94 / 15.16 / 14.75 (R² 0.7858) |
| Single deeds 2026 Q1–Q2, served (all / apt / plot) | 23.09 / 24.64 / 22.42 | 22.33 / 24.63 / 20.67 |

## Follow-up checks (2026-12-21)

1. Ranges, same procedure for both (size fit on 2026 deeds, market-deal trim, served conformal calibrated on 2026 Q1,
   tested on Q2-2026, 956 deals; scratch `band_cmp.py`):

   | Riyadh Q2-2026 | v18 coverage / median ± | hybrid coverage / median ± |
   |---|---|---|
   | all (956) | 84.5% / ±57.3% | 84.1% / ±55.1% |
   | apartments (525) | 83.4% / ±68.7% | 83.4% / ±68.7% |
   | plots (431) | 85.8% / ±57.3% | 84.9% / ±55.1% |

   The hybrid's bands are not wider (plots 2.2 points narrower at about the same coverage): no refit needed.
2. Leak-free unseen-district CV (EXP=cvfix, per-row honest OOF dumped; `16_cvfix_hybrid.sh`, `17_cv_hybrid.py`):
   hybrid (plot rows from the plots model, others from v18) 17.42% / R² 0.6098 vs v18 17.63% / 0.6022, 3 seeds
   (17.37 / 17.68 / 17.20); plots 30.53 → 29.43, apartments 12.11 = 12.11. On the site via riyadh_accuracy.json.
3. `model_version` = `riyadh_v18_hybrid_plots` (meta `base_model_version` = riyadh_v18); display name "Stack v18 hybrid
   (plots + time-adjusted price)"; scatter_riyadh.json rebuilt from the hybrid holdout (models/candidates/hybrid_s42).
   Through-the-app point-in-time scores unchanged after the rename.
