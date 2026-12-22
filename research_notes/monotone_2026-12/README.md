# Total price never falls with area: Riyadh apartments and plots, Jeddah plots (2026-12-22, local only)

## Riyadh: already monotone by construction (no change)

The Riyadh models never see the area: they price a district x type x quarter median (SAR/m2). The area enters
only through the serving size adjustment psqm x exp(b * clip(log(area / a0), ±1.5) + c), so the total is
area^(1 + b) inside the clip and proportional to the area outside it. b = −0.42 (apartments), −0.18 (plots);
cross-fit by quarter −0.40 / −0.45 and −0.26 / −0.14. All > −1, so the total always rises. Check through the app
(`riyadh_api_sweep.py`, `riyadh_api_sweep.txt`): 4 districts (Al-Wurud, Al-Sahafa, Al-Manakh, Al-Munsiyah),
apartments 20-250 m2 by 1 m2 and plots 150-6,000 m2 by 25 m2: 0 drops in 1,856 steps. A constraint would change
nothing.

## Jeddah: the served L1 model is not monotone

The model reads `log_area` and `rel_area` directly, and the labeller's `p_apt` also moves with the area digits
(round areas). Sweep of each 2026 Q2-Q3 deed's area over x0.5 ... x2 (seed 42, served style,
`size_sweep_seed42` in `check_summary.json`): the total falls somewhere for **31.5% of plot deeds** (median worst
drop 5.7%) and 1.5% of apartments; with `p_apt` held at the deed's own value, 25.2% / 0.6%.

Two fixes, 6 seeds, served style on every deed (MedAPE %; `JEDDAH_MONO=1`, `JEDDAH_ENVELOPE=1` in
`training/train_jeddah_stack.py`):

| split | segment | L1 (served) | monotone model | serving envelope: max below | serving envelope: isotonic |
|---|---|---|---|---|---|
| 2026 Q1 | all | **13.97** | 15.39 | 14.20 | 14.03 |
| | apartment | **12.40** | 12.77 | 12.40 | 12.41 |
| | plot | **17.64** | 18.86 | 18.80 | 17.99 |
| 2026 Q2-Q3 | all | **15.09** | 15.72 | 15.24 | 15.16 |
| | apartment | **13.47** | 13.61 | 13.48 | 13.48 |
| | plot | **18.11** | 19.25 | 18.47 | 18.33 |

- Monotone model: the base models learn the log total price under an increasing constraint on `log_area` and
  `rel_area`, non-negative meta weights. LightGBM refuses monotone constraints with L1 and XGBoost's absolute error
  breaks them, so those two use Huber (0.15) here (CatBoost keeps MAE): part of the loss may be the loss change.
  Sweep: 0 drops with `p_apt` fixed, 12.8% of plots still drop through the labeller. Worse by 0.6-1.4 points.
- Envelope (no retrain): the model's total on a 3% log grid over [area / 8, area x 8] with the labeller held at
  the deed's own area; "max below" = the max total at or below the area (only raises prices), "isotonic" = an
  increasing isotonic fit over the grid read at the area. Isotonic changes 17-18% of deeds and costs 0.06-0.07
  points overall (plots +0.2 to +0.35), worse on every seed; "max below" costs more.

No fix improves accuracy; the isotonic envelope buys a consistent price curve for ~0.07 points. Not adopted
(nothing served changes the price); it is a product choice.

## Size warnings (served code on this branch, price unchanged)

Error by area on the same point-in-time deeds:

| city | segment | n | MedAPE | bias | all of the type |
|---|---|---|---|---|---|
| Riyadh 2026 Q1-Q2 | apartments < 40 m2 | 18 | 52.7 | −25.8% | 25.8 |
| | apartments 40-60 m2 | 22 | 42.9 | +22.6% | |
| | plots 900-2,000 m2 | 83 | 35.1 | −21.2% | 22.8 |
| | plots >= 2,000 m2 | 42 | 41.0 | +0.4% | |
| Jeddah 2026 Q2-Q3 | apartments < 60 m2 | 5 | 38.4 | −48.5% | 13.5 |
| | plots 2,000-5,000 m2 | 56 | 24.6 | −1.5% | 18.1 |
| | plots >= 5,000 m2 | 23 | 44.8 | −10.2% | |

New warnings (the result then reads "low" confidence): `SMALL_APARTMENT` (apartment < 40 m2, both cities; Jeddah
has no test deed that small), `RIYADH_LARGE_PLOT` (>= 2,000 m2), `JEDDAH_LARGE_PLOT` (>= 5,000 m2); texts in
`frontend/shared/i18n/{en,ar}.json`.
