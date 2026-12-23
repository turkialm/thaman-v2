# THAMAN — Developer Guide for Claude

## Project
AI-powered property valuation (AVM) for NYC + Riyadh.
BSc graduation project — Umm Al-Qura University, 2026.

## Quick Start
```bash
cd /Users/totam/Desktop/THAMAN/thaman-app
uvicorn api.main:app --port 8000          # start API
python -m pytest tests/ -v               # run all 244 tests
open http://localhost:8000/ui             # open UI (ES modules need the server)
```

## Permanent rules (from docs/LEARNING_LEDGER.md, approved 2026-12-11)
1. A score for a past sale may only use inputs and lookup tables dated before that sale: lag maps, medians, fill values, calibrations (L-12, L-19). Today's API scoring old sales looks ahead.
2. Time user-facing steps (click → feedback, click → price, first load) on the live Space, not only on localhost (L-21).
3. Alarm on error, not on input mix; compare only data that went through the same selection (L-20).
4. Accept a model change only on the mean of ≥ 3 seeds on the identical holdout (L-11).

## Architecture

```
api/main.py          FastAPI v2 — /predict (NYC), /predict/riyadh, /nearby, /batch, /health
models/scorer.py     ThamanScorer — loads NYC stack (v22, 134 features) + Riyadh stack (v18, 117 features)
api/spatial.py       SpatialLookup — NTA, subway, parks, waterfront, commuter rail, income, etc.
api/unified.py       GET /api/{city}/meta, /api/{city}/outline, POST /api/{city}/predict (v2 UI)
api/city_meta.py     per-city config served by /meta (types, fields, overlays, batch field maps)
frontend/            v2 unified UI — index.html → app/main.js; shared/ui/*.js components,
                     shared/tokens.css, shared/i18n/{en,ar}.json, shared/cities.js, shared/features.js
frontend/method.html "How we price" page (app/method.js): method, accuracy read live from /metrics (riyadh.deed_by_type), range meaning, limits, sources; strings method.* in i18n
frontend/charts.html Analytics dashboard — live out-of-time accuracy card (/metrics live_accuracy), model versions, borough breakdown, feature importance
training/            train_nyc_stack.py (NYC), train_riyadh_stack.py (Riyadh live; v13 = 2025–26-holdout recipe)
tests/               244 tests across 20 files — api, scorer, parity, SHAP, regression, serving skew, conformal, monitor, UI contract
```

## Models

### NYC Stack v22 (FULLY FROZEN 2026-12-16 — no retrain, no refresh; Saudi focus)
- Frozen 2026-12-16 by the user: NYC serving stays as is; no retrain, no quarterly refresh (`quarterly_refresh_nyc.py` exits unless `--unfreeze`), `/health` `nyc_sales` never alerts. NYC training/refresh inputs (PLUTO 25v4/26v3, Overture places, features_v6/v7, census tracts, noise/crime/livability, new rolling sales, NYC holdout) archived to private HF dataset `Turki-Almurahhem/thaman-data-backup` (SHA256SUMS_nyc) and deleted locally. Serving files (features.csv, sales_geocoded.csv, POI npz ...) still come from the hub.
- Training holdout: R² = 0.6495, MedAPE = 20.32%, 134 features
- Live accuracy on 7,999 unseen Feb–Oct 2026 sales through the real API (2026-12-09): MedAPE 16.37% after the serving-skew fixes (was 20.87%; NTA lookup had always failed), then market calibration (borough × class offsets; Manhattan 38.8 → 24.9% out of time). Manhattan remains the weakest borough.
- Co-op/condo apartments (co-op D0 D4 C6 C8; residential condo R0–R4 R6 R9 RD RM RR): the model learned them against whole-building area/units, so they are priced from **same-building comparables** instead (`valuation_method: building_comparables`): log p = (n_b·m_b + 0.5·m_near)/(n_b + 0.5), m_near = 10 nearest same-family unit sales ≤ 1 km (ties broken by row, not by scipy: L-26). Condos also use the entered floor area vs the building's median unit (DOF assessment roll `data/raw/dof_condo_units/dof_condo_units_2026.csv`, NYC Open Data 8y4t-faws, condo unit lots, no owner field; elasticity 0.84 fitted out of time on 2025). Bulk deeds (one total price on ≥ 3 units) are dropped. Sales from 2025 on have no BIN: they borrow it from earlier sales of the same block + address or lot (`fill_bin`, L-38); condos are keyed by DOF-roll condominium number (L-39); the rest by block + normalised address (`norm_address`, L-37). 2026 out of time (21,082 unit sales): MedAPE 20.1% (condo 17.8, co-op 23.1), bias −1%; ranges from rolling 2026 residuals per evidence × borough × family, 80.7% on H2 (median ±61%). Table `data/processed/nyc_unit_comps.json` ← `python scripts/serving_fits/build_nyc_unit_comps.py` (needs the roll; refresh it yearly). Co-ops stay size-blind (no unit data).
- 2025–26 condo sales: condo unit lots (1001+) aren't in PLUTO, so the Feb 2025+ append left 40,749 of them unlocated/unclassed → `python scripts/data_nyc/fix_nyc_condo_sales.py` (location from the building's earlier rows or the block's billing lot 7501+; also back-fills NTA for any located row). Rerun after appending sales.
- Confidence label (UI `confidence()`: range width < 0.61 high, < 1.05 medium; real warnings → low) checked 2026-12-09 on unseen sales: NYC buildings MedAPE high 12.9 / medium 16.2 / low 37.9%; Riyadh deals medium 19.1 / low 31.3% (no high: ranges too wide); NYC apartments H2 2026 out of time medium 18.0 / low 23.0%. Ordered everywhere → cut-offs kept. Riyadh re-checked 2026-12-12 (L-28): the label reads the server's `label_width` (type-level width; plots by price tier) → medium < low on 3 out-of-time splits, within every type; buildings read low, apartments medium, no high.
- Calibration has a separate borough|MF group for 7+ unit rentals in BX/BK/QN (2026 rent-stabilised distress; multifamily 69% → 45% MedAPE out of time).
- Stack: XGB-A + XGB-B + LGB + CatBoost + Ridge meta
- Key features: NTA encoding, subway proximity, school scores, park distance, waterfront, BBL history, income, flood zone, landmarks, NTA×bldgtype temporal lags
- Spatial 10-fold GroupKFold CV by NTA

### Jeddah Stack v1 (deployed 2026-12-19)
- Open data only: MOJ deeds, REGA, OSM polygons. 15 features ("typed" recipe of the Jeddah prototype v10). Apartment and plot only.
- `training/train_jeddah_stack.py check|fit` (JEDDAH_PROTO = prototype dir). Serving: `models/jeddah.py` (JeddahModel); unified `/api/jeddah/*`, `/layers/jeddah-district`, `/batch/jeddah`.
- 6-seed served-style MedAPE on every deed (IQR outliers kept, L-45): 2026 Q2–Q3 15.33% on 7,594 deeds (apt 13.32, plot 19.06; simple district-lag baseline 16.14, apt 13.51, plot 21.97); 2026 Q1 14.48%. Clean deeds only (the pre-L-45 figure): 14.04% (apt 12.53, plot 16.76). Ranges fitted on all deeds, buckets < 100 residuals use their type's (`MIN_GROUP`): Q3 coverage 81.6%, median ±34.7% (clean-deed fit 81.2% / ±29.5%). `train_jeddah_stack.py meta` rewrites the metrics in `models/jeddah_meta.json` from the check without a refit.
- Notes: `research_notes/jeddah_launch_2026-12/README.md`. Tests: `tests/test_jeddah.py` (15, skipped without the pkl; deployed 2026-12-19, hub 4f8976b2).
- L1 loss (deployed 2026-12-22 from branch jeddah-l1: hub a80023af, Space 865d072; GitHub main a7867be): base models fit log SAR/m² by L1 (conditional median; `JEDDAH_LOSS`, default l1, l2 = v1), `model_version` jeddah_v1_l1. 6 seeds served style on every deed, better on every seed: 2026 Q2–Q3 15.33 → 15.09% (apt 13.32 → 13.47, plot 19.06 → 18.11; PE10 34.8 → 35.2, PE20 60.6 → 61.0), Q1 14.48 → 13.97%; clean deeds 14.04 → 13.99; ranges Q3 81.0% / ±34.7%; final-fit OOF 15.25 → 14.76. Riyadh L1/Huber worse (holdout 14.68 → 15.30 / 15.66): `research_notes/median_loss_2026-12/README.md`.

### Size warnings (deployed 2026-12-22: Space c3420fd, GitHub 23014ac; no hub change)
- `SMALL_APARTMENT` (apartment < 40 m²; Riyadh 2026 deeds MedAPE 52.7% on 18 vs 25.8%), `RIYADH_LARGE_PLOT` (≥ 2,000 m²; 41.0% on 42 vs 22.8%), `JEDDAH_LARGE_PLOT` (≥ 5,000 m²; 44.8% on 23 vs 18.1%). Price unchanged; the result reads low confidence. `api/main.py` `_riyadh_size_warning`, `models/jeddah.py` `size_warning`. Notes: `research_notes/monotone_2026-12/README.md` (Riyadh total is monotone in area by construction; Jeddah's is not for 31.5% of plot deeds, the fixes cost accuracy and were not adopted).
- Precision of the headline figures (district-cluster bootstrap by quarter): `research_notes/bootstrap_ci_2026-12/` (Riyadh deeds 24.35 [21.6, 27.5], holdout 14.68 [12.1, 18.0]; Jeddah Q2–Q3 15.09 [14.2, 16.4]).

### Riyadh hybrid: plots model (deployed 2026-12-21: hub 4ed1b0f2, Space 61c8887; audit fixes L-44 deployed: hub c6fe8a1e, Space aa4f09c; outlier-filter fix L-45 + ranges L-46 deployed: hub bf150ef4, Space e0aab31)
- Residential plots priced by v18 + time-adjusted district price (`EXP=...,timeadj,timeadjplots`, seed 42, `models/riyadh_stack_plots.pkl`, `riyadh_meta.json` `plots_model`, 124 features); apartments, villas, buildings stay on the v18 stack (identical served prices on 4,601 PIT apartment deeds). Time-adjusted features from MOJ deeds + REGA only (leakage-checked, earlier quarters only): `data/processed/riyadh_timeadj_plots.json` ← `scripts/serving_fits/build_riyadh_timeadj_plots.py`; serving reads the quarter after the lag map's latest cell quarter (2026 Q3 now), never later (extrapolated index, L-42).
- 3 seeds vs v18 (MedAPE, plots): holdout cells 16.02 → 14.31, 2026 deeds served 22.05 → 20.64, Q1 21.31 → 20.17, Q2 21.17 → 19.01 (every seed). Hybrid seed 42 served: holdout 15.61 → 14.94; 2026 deeds, size adjustment cross-fit by quarter (L-44), 23.76 → 22.78 (plots 23.07 → 21.35, apartments 24.54 → 24.54; in-sample they read 23.09 → 22.33). Since L-45 every 2026 deed counts, the cleaner's IQR outliers included (3,083 deeds, 182 outliers): 25.28 → 24.25 (plots 24.57 → 22.71, apartments 25.85 → 25.85); clean deeds only 23.58 → 22.56. Notes: `research_notes/retrain_2026-12/results_v18/RESULTS_plots.md`. `model_version` riyadh_v18_hybrid_plots. Leak-free CV (cvfix, district price history kept) hybrid 17.42% / R² 0.61 (v18 17.63 / 0.60); no price history (cvfixlag, `ta_*` hidden too since L-44) hybrid 31.20 / 0.36 (v18 31.13 / 0.36; plots 39.74 vs 39.11: no gain for a district with no history). Q2-2026 ranges: hybrid 84.1% / ±55.1% vs v18 84.5% / ±57.3% (plots 84.9 / ±55.1 vs 85.8 / ±57.3). Since L-45 the ranges are fitted on every deed (no IQR or IAAO trim): Q2 84.6% / ±84.2%, every Riyadh type "low". L-46 (deployed with L-45): groups = type × the district's own price dispersion over its 4 earlier quarters of MOJ deeds (IQR of log SAR/m², tertiles d0–d2, < 5 deeds `nohist`; table `district_dispersion` inside `conformal_riyadh.json`), stale-lag deeds a calibrated `stale` group (no stale factor on top for apartments/plots; villas/buildings keep the tier + factor). Q2 as served: coverage 85.9 → 81.9% (apt 80.3, plot 83.9), mean log width −10%; apartments d0 ±36% … d2 ±153%, plots ±54–93%, stale ±134–139%; 48% of deeds read "medium" (MedAPE 16.7 / 18.1%) vs "low" (34.6 / 32.9%). Scoreboard and backtest use the same groups.
- L-48 refit (2026-12-23, local branch riyadh-l48-refit): PIT deed scores, size line, ranges and `riyadh_accuracy.json` re-run with the per-quarter scorer: deeds 24.25 → 24.27% (apt 25.76, plot 22.75; v18 alone 25.08), plot level +6.1 → +4.0% (plot prices −2 to −3%), ranges ±36–152 apt / ±55–98 plots, Q2 coverage 81.9%. `district_medape` refit kept out (hub file): `research_notes/riyadh_l48_refit_2026-12/`.
- Space pushes are snapshot commits on the Space's own history (parent = Space HEAD, tree = the branch minus `docs/screenshots/*.png`, README with the Space front matter; `git add -A -f`), never a force-push. The L-44 branch changes `riyadh_meta.json` (`district_medape`), so its deploy needs that file on the hub, then `HUB_REVISION` + `hub_manifest.py` (L27 fails until then), and a Space push.

### Riyadh Stack v18 (deployed 2026-12-18; open data only)
- v17 recipe + `EXP=reifix,typedtmpl`, seed 42, CUTOFF 20261, 117 features. Fixes the data plan audit's train/serve mismatches (2026-12-17, findings 3-5): the app served REI (`rei_residential_qtr_idx`, `rei_apt_idx`, `rei_yoy_change`, `rei_qoq_change`) as each district's all-history median and `district_type_encoded` as the district's all-type median (plots +48%). Training now uses clean GASTAT Index rows, point in time (latest published quarter strictly before the sale), and gap-fill rows get their own type's encoding; serving reads the same tables from `riyadh_meta.json` (`rei_clean`, `district_type_encoded_map`, `serve_typed_encoding`) in `RiyadhSpatialLookup.apply_training_consistent` (api/spatial.py). The served REI uses the latest GASTAT quarter before today (2025 Q3), so point-in-time deed scores of 2025 Q3 see that quarter's index (G2 raw 23.12 vs 23.01 per-deed).
- Holdout (same 215 MOJ 2026 rows): R² 0.7752, MedAPE 15.61% (v17 0.7914 / 17.51%; apt 15.16, plot 16.39). 6-seed means vs v17 (`research_notes/v17_fixes_2026-12/RESULTS.md`, branch riyadh-v17-fixes): G1 15.70 vs 17.95, G2 PIT 22.29 vs 25.35, Q2-2026 deeds 22.26 vs 24.93, REGA villas 15.33 vs 17.60, better on every seed. Through the app (seed 42): Q2-2026 served 22.20 (v17 24.64), raw 22.95; villas 15.63 (v17 16.82); ranges ±57% median, Q2 coverage 84.4%; monitor Riyadh 18.72 (v17 baseline 20.5), re-baselined.
- GASTAT index roll-forward (2026-12-19, L-42): the served Riyadh price moves by the GASTAT Riyadh-region index from the lag map's quarter (2026 Q2) to the latest quarter published before today (`_riyadh_index_log`, `data/processed/riyadh_index_rollforward.json` ← `scripts/serving_fits/build_riyadh_index_rollforward.py`, run in the quarterly refresh). 3 seeds, 2026 deeds, lags 3 quarters behind: 26.94 → 26.60%. Do NOT extend `rei_clean` past the lags (fresh REI + stale lags: 26.94 → 27.90%). Factor 0.9998 on 2026-12-19.
- Riyadh cross-validation (L-43, 2026-12-21): the OOF numbers in this file (v13–v18, ~8.3–8.9%, R² ~0.92–0.93) are leaky: the district target encodings and district price stats are computed once on the whole work set, so a GroupKFold validation district carried its own price mean. Honest OOF (EXP=cvfix: validation rows get training-fold stats; report only, model unchanged): v18 3 seeds R² 0.60, MedAPE 17.63% (17.59 / 17.79 / 17.51) vs leaky 0.92 / 8.75%. It keeps the district's own earlier prices (lags): a district with known price history. A district with no price history of its own (EXP=cvfixlag, lags = city level too): v18 31.13% / R² 0.36, hybrid 31.20% / 0.36 (APT_CHECK.md, L-44; apartments 12.1 → 25.8). For known districts use the time holdout (15.6%) and point-in-time deeds. Never quote the leaky OOF as accuracy. The meta still carries the leaky `oof_r2` / `oof_medape_pct` until the next retrain; the API serves the in-fold figures instead from `data/processed/riyadh_accuracy.json` (← `scripts/serving_fits/build_riyadh_accuracy.py`: hybrid: single 2026 deeds 24.3% cross-fit, outliers kept (apt 25.9, plot 22.7; v18 25.3; clean deeds 22.6), holdout cells 14.9%, CV known district history 17.4%, no history 31.2%). The result card's typical error for a district outside `district_medape` is the single-deed MedAPE of its type, not the 15.6% of district cells. Rebuild after any Riyadh serving fit.
- T1 apartment size table not adopted (helps v17, not v18). RCRC features kept (without them: G1 +0.7 pt, others flat).

### Riyadh Stack v17 (2026-12-18; open data only, NO Suhail anywhere; live until v18)
- Suhail's terms forbid using its data without written consent → removed from training, serving, fits, monitor, scripts and tests. Recipe `EXP=leakfix,typedfill,mojext`, seed 42, CUTOFF 20261: REGA district×type indicators 2018–2025 Q3 + MOJ open-deed cells (area rule: < 250 m² apartment, else plot) 2025 Q4; holdout = MOJ cells 2026 Q1–Q2 (215 rows). 117 features (`log_suhail_n_trans` gone). Holdout R² 0.7914, MedAPE 17.51% (v16 same rows 0.7995 / 21.28%; 6-seed mean 17.95). OOF 0.9206 / 8.88%.
- Deeds: `data/processed/riyadh_moj_deeds.csv` ← `scripts/data_riyadh/clean_moj_deeds.py` (MOJ open data, tracked; Riyadh city ends 2026 Q2: deeds moved to the Real Estate Registry, so lags cannot move past 2026 Q2 without a new open typed source → /health alerts from 2027 Q1).
- Serving cells `riyadh_district_type_quarter_medians.csv` = the trainer's rows (`refresh_riyadh_serving_lags.py --cells-from <run>/df.pkl`); lag map rebuilt from scratch (430 cells; no `_serving.csv`, no carried-over cells), std1 = trainer rule (fill 284.2). Villas/buildings have no MOJ type → their cells end 2025 Q3 or earlier → always `RIYADH_STALE_DISTRICT`.
- Point-in-time deed scores `riyadh_moj_pit_preds_raw.csv` ← `score_riyadh_deals_pit.py` (lag map + stack district lookup rebuilt before each quarter, district_ok only). Size adjustment, ranges (80% for every type; no tuned per-type alpha), stale factors (apt 1.30, plot 1.50, villa/bldg 1.30) and `district_medape` (`fit_riyadh_district_medape.py`, 46 districts ≥ 20 deeds) fitted on 2026 deeds only (2025 cells are in training).
- Checks (MedAPE %, v16 → v17): Gate 2 PIT 8,147 deeds 25.77 → 25.48 served (25.21 raw; NSb 6-seed 25.00); Q2-2026 1,047 deeds 27.85 → 24.64 served with size fit on Q1 only (26.53 raw; 6-seed 26.41); REGA villas 16.9 → 15.4 (6-seed 17.6); Q2 range coverage 84.2% (fit on Q1). Buildings removed from the UI (13 training rows, nothing open to check). Transactions heatmap endpoint returns empty.

### Riyadh Stack v16 (2026-12-18; no listing data at all; live until v17 deploys)
- v15 recipe without the 4 `aqar_*` features (SA_Aqar: Kaggle copy of scraped Aqar listings, "Data files © Original Authors", no open licence): 118 features. Holdout 2026 (479 rows): R² 0.7561, MedAPE 15.42% (live v15 on the same rows 0.7522 / 15.34). OOF R² 0.9238, MedAPE 8.77%.
- 6-seed means vs v15 (NoHB): Gate 1 15.34 vs 15.25, Q2-2026 deeds 25.25 vs 25.02, Suhail 2026 18.43 vs 18.14, REGA villa check 17.20 vs 17.08: small loss, accepted for licensing.
- Raw `SA_Aqar.csv` and `suhail_riyadh_tx_raw.csv` are no longer in git (gitignored; Suhail's terms forbid copying its data). Suhail deals still feed training and serving lags pending Suhail's reply to a permission request. Ranges refit (served coverage 84.4%).
- Feature tables `features_riyadh*.csv` no longer carry the `aqar_*` columns.
- Individual Suhail deal files (`riyadh_deals_serving_preds*.csv`, `riyadh_deals_pit_preds_raw.csv`) and the monitor's Riyadh cases (`monitor_benchmark_riyadh.json`) are local and gitignored (2026-12-18, wiped from git history); the tracked `monitor_benchmark.json` has `riyadh: []` and the monitor skips Riyadh without the local file.

### Riyadh Stack v15 (2026-12-17; replaced by v16)
- v14 recipe (`EXP=leakfix,typedfill`, seed 42) on 122 features: all 27 for-sale listing features removed (the 4 `aqar_*` rental features from the public SA_Aqar dataset stay). Holdout 2026 (479 rows): R² 0.7522, MedAPE 15.34% (live v14 on the same rows 15.32).
- 6-seed means vs v14: Q2-2026 deeds 25.20 vs 24.96 (apartments 18.62 vs 17.84, villas 32.73 vs 31.23, plots 30.22 vs 29.64), Suhail 2026 17.12 vs 17.63, REGA villa check 17.08 vs 16.3. Ranges refit: served coverage 84.5% after 2026-06-13.
- Serving needs the hub upload of `riyadh_stack.pkl`, `riyadh_meta.json`, `features_riyadh_v2.csv`, `features_riyadh.csv`, then `HUB_REVISION` + `hub_manifest.py` (L27 fails until then). Size adjustment still the v14 fit.

### Riyadh Stack v14 (adopted 2026-12-09; replaced by v15; v13 archived in models/archive/riyadh_v13/)
- v13 recipe trained through 2025 (7,294 rows); holdout = all of 2026 (479 rows): R² 0.7462, MedAPE 15.45% (apt 13.78 / plot 18.02 / bldg 14.91; no 2026 villa deals). OOF R² 0.9243, MedAPE 8.63%.
- Live v13 on the identical 2026 rows: R² 0.6942, MedAPE 18.09% → v14 adopted. Live v14 on the full-scrape 2026 holdout (978 rows, 2026-12-13): R² 0.769, MedAPE 14.73%; retraining on the full scrape ties it (EXP=fullscrape, next baseline). Trainer: `training/train_riyadh_stack.py` (CUTOFF env, default 20261).
- Experiments (Phase 2, 2026-12-11): `python scripts/experiments/riyadh_experiments.py <cfg> ...` trains each config on 3 seeds (EXP flags in the trainer, output `models/candidates/exp_*`) and appends to `docs/EXPERIMENTS.csv`; `--report` summarises. Training is deterministic now (ledger L-11); honest v14-recipe baseline 16.14% ± 0.07 (v14's 15.45% was a favourable draw). Accepted for the next retrain: `EXP=leakfix,typedfill` (15.42%); rejected: ebshrink, typedtmpl, nbrlag.
- Out-of-time scoreboard (both cities, fit before 2026-07-01, test after; MedAPE, IAAO ratio/COD/PRD, range coverage per segment): `python scripts/monitoring/scoreboard.py`. Riyadh honest 20.4% on 1,964 distinct deals, range coverage 85.5% (2026-12-13, after the L-33 scraper fix; was 21.9%; bulk batches once; ledger L-19, L-23).
- Riyadh ranges (`fit_conformal_riyadh.py`): point-in-time scores × served size adjustment, bulk batches counted once (`market_deals`), plots at 85% and apartments at 75% nominal (`ALPHA_BY_TYPE`; ~83% each on later deals, L-23/L-24; recheck at each refresh). The deal sample is drawn order-independently (`draw_sample`, L-25); small tiers (plot/building >6k) still carry ±5–15 pt sampling noise. Plot ranges are wide (cheap plots ±123%) by design: that is their real error.
- Learning engine (Phase 4): `python scripts/monitoring/backtest.py` replays the serving fits walk-forward per month (raw / quarterly / monthly refit; quarterly is enough); `python scripts/monitoring/drift_report.py` = served bias per month + input PSI (diagnostic), exit 1 on bias > 10% in the last 3 months or trend > 1.5 pp/month. Riyadh deal reports need point-in-time scores: `python scripts/serving_fits/score_riyadh_deals_pit.py` (lag map before each deal's quarter; today's API looks ahead). All three run inside both quarterly refresh scripts.
- After any retrain: `python scripts/serving_fits/refresh_riyadh_serving_lags.py`, `python scripts/serving_fits/fit_conformal_riyadh.py`, `python scripts/figures/scatter_riyadh_from_holdout.py`.
- Stale districts (L-30): cells with no recent Suhail deals (125 of 533 after the L-33 scraper fix; was 272 when the scraper's ID range missed half the city). A cell > 2 quarters behind the map's latest (or no cell, L-31: `RIYADH_NO_DISTRICT_TYPE`) gets a wider range (`_RIYADH_STALE_RANGE_FACTOR`; missing plot cells are filled from the district's other types × city ratio, L-32) and warning `RIYADH_STALE_DISTRICT` with its last quarter; price unchanged. The monitor benchmark (Suhail deals) barely sees them. Fix needs typed data (REGA district indicators / registry rollout). Missing-cell fallbacks A/B: `python scripts/experiments/riyadh_missing_cell_fallbacks.py` (`--count` runs in each refresh; switch apartments to the nearest-district fill only at ≥ 50 no-cell deals, 22 on 2026-12-13).
- Size adjustment (serving, model unchanged): psqm × exp(b·clip(log(area/a0)) + c) per type, `data/processed/riyadh_size_adjustment.json` ← `python scripts/serving_fits/fit_riyadh_size_adjustment.py` (fits on `riyadh_deals_serving_preds_raw.csv` = pre-adjustment scores; never on the adjusted file). Individual deals out of time 25.3 → 20.4%; apartments 21 → 14%. Shown as a `size_adjustment` driver. Villas unadjusted (no deals).

### Riyadh Stack v13 (previous; v12 archived in models/archive/riyadh_v12/)
- Holdout (2025 Q1 → 2026 Q4, 1,980 rows): R² = 0.8142, MedAPE = 14.01%, 149 features (same list as v12)
- Live v12 on the same holdout: R² 0.7875, MedAPE 15.90% → v13 adopted. (v12's own thesis holdout, 2025 Q1–2026 Q2, 1,730 rows: R² 0.8014, MedAPE 15.59%)
- OOF R² = 0.9328, MedAPE = 8.40%; trained on 2018–2024 (5,793 rows incl. 2024 Q2 gap fill)
- Training: v13 trainer (since removed) — wrote to models/candidates/ and scored the live model on the same holdout (`comparison.json`); promote by copying pkl + meta.
- New data inputs: Suhail combined (fixed paging) to Dec 2026, REGA typed aggregates (2024 Q2). Variant B (+30 district features: megaproject distances, OSM amenities, rents) gave no gain → not adopted.
- Stack: XGB-A + XGB-B + LGB + CatBoost + Ridge meta; 5-fold GroupKFold CV by district

## Key Files
| File | Purpose |
|---|---|
| `models/thaman_stack.pkl` | NYC v22 trained stack (134 features) |
| `models/riyadh_stack.pkl` | Riyadh v18 trained stack (117 features, open data only) |
| `models/meta.json` | NYC feature names, NTA encodings, BBL lookup, income lookup |
| `models/riyadh_meta.json` | Riyadh feature names, district encodings, metro lookup |
| `api/main.py` | FastAPI endpoints — feature engineering at inference time |
| `models/scorer.py` | ThamanScorer.predict(), explain(), adaptive_confidence() |
| `api/spatial.py` | SpatialLookup — all geospatial feature enrichment (NYC) |
| `models/stack_shap.py` | Exact stack SHAP: φ(f)=Σ w_m φ(g_m), per-model TreeSHAP on predict()'s tree range, threaded + LRU cache; CatBoost trees exported to shap's C++ TreeSHAP (57 vs 145 ms NYC, equal to 1e-9) only when it is the sole foreground explanation in flight (holds the GIL); background prefetches use their own pool (L-22) |
| `models/conformal.py` | Mondrian split-conformal ranges (80%), tables `data/processed/conformal_{nyc,riyadh}.json` ← `scripts/serving_fits/fit_conformal_{nyc,riyadh}.py` (refit after any model change) |

## Adding New Model Versions

1. Update `training/train_nyc_stack.py` — add feature computation block, update version string, update `meta.update({})` with new lookup maps.
2. Run training: `python training/train_nyc_stack.py` (~70 min).
3. Update `models/scorer.py` — add new version string to BOTH version lists in `__init__` and `_predict_raw`.
4. Update `api/main.py` — add feature injection block for new features.
5. Model name/metrics reach the UI via the API response (`model`, `medape`) — no frontend edit. New model features need a label entry in `frontend/shared/features.js` (contract test enforces it).
6. (removed — `app.js` deleted in v2 UI)
7. Update `frontend/charts.html` — NYC_VERSIONS array, baseline chart, stack compare chart.
8. Update `tests/test_regression.py` — re-pin expected_price values. The daily cloud routine (trig_01BWeVY2zBduBHj6WgxFQQS3) hard-codes two of them (Al-Wurud villa 24.7136/46.6753, Bed-Stuy A1 house): update its bands in the same change (L-40).
9. Update `tests/test_scorer.py` and `tests/test_feature_parity.py` — feature count assertions.
10. Run `pytest tests/ -v` — confirm 244/244. UI checks: `python scripts/ui_checks/identity_proof.py` (API on :8000) must print 0 differing; `python scripts/ui_checks/check_contrast.py` 0 failures.

## Data files on the HF Space
The Space image only has what the `Dockerfile` COPYs (small, git-tracked files) plus what
`download_models.py` `FILES` pulls from the `Turki-Almurahhem/thaman-models` hub repo — at image
build time, at the pinned `HUB_REVISION`. **After any hub upload, set `HUB_REVISION` to the new hub
commit sha** (test_ledger_guards L8 fails until you do), or the live Space keeps the old files.
Then run `python scripts/deploy/hub_manifest.py` (test L27 hashes every local hub file against it: local must equal the Space, L-27).
A new data file the API reads must go in one of those two places, or the live Space
silently degrades. Map-layer stats are precomputed:
- `data/processed/nta_layer_stats.json` ← `python scripts/data_nyc/build_nta_layer_stats.py`
- Riyadh transactions heatmap: retired with the Suhail data (v17); `/layers/riyadh-heatmap` returns an empty layer.
- `data/processed/riyadh_market.json` (district trends + GASTAT REPI, `/riyadh/district-trend`, `/riyadh/market-index`) ← `python scripts/data_riyadh/build_riyadh_market_json.py`
- `data/processed/riyadh_district_polygons.geojson` overlay props (rent, price-to-rent, growth_5y) ← `python scripts/data_riyadh/enrich_district_polygons_market.py`
- `data/processed/scatter_riyadh.json` ← `python scripts/figures/scatter_riyadh_from_holdout.py`
- NYC NTA feature medians (crime, income, POI, environment, trend) `data/processed/nyc_nta_feature_stats.json` ← `python scripts/data_nyc/build_nyc_nta_feature_stats.py` (from features_v7.csv, the training table; the Space has no v7)
- NYC market calibration `data/processed/nyc_market_calibration.json` ← `python scripts/serving_fits/fit_nyc_market_calibration.py` (borough×class log-offsets on unseen 2026 sales; refit after any NYC serving change, then `fit_conformal_nyc.py`)
- Weekly monitor: `python scripts/monitoring/accuracy_monitor.py` (live by default; exit 1 on alert) scores `data/processed/monitor_benchmark.json` (← `scripts/monitoring/build_monitor_benchmark.py`, 150 NYC + 150 Riyadh unseen sales at their real sizes + 150 NYC co-op/condo apartments, which fail unless priced by building comparables) and reads `/health` `data_freshness`. Rebuild the benchmark baseline after any intended accuracy change. Its apartment cases sit inside the comps table's history, so judge comps-table changes on point-in-time splits, not on it (L-39).
- **(FROZEN 2026-12-16 — do not run) Quarterly NYC refresh: `python scripts/refresh/quarterly_refresh_nyc.py --unfreeze`** — Socrata rolling sales after the last sale → PLUTO 26v3 location + NTA → append to `data/raw/sales_geocoded.csv` (hub) → condo fix → apartment comparables → raw scores of the last 12 months (never before 2026-02-01, v22's train end) → calibration refit → NYC ranges → tests → monitor before/after + re-baseline → deploy checklist. No-op without new sales. `--skip-fetch` refits on the current file. `/health` `data_freshness.nyc_sales` = latest sale the calibration was fitted on (alerts > 2 quarters); the quarterly cloud reminder (Feb/May/Aug/Nov 15) covers both cities.
- Refresh dry run 2026-12-10 (`--skip-fetch`, both cities, outputs snapshotted and restored): 178/178 tests each, monitor unchanged, calibration ±0.0001, NYC ranges ±0.0013, Riyadh ranges within 5 pts (re-scored deals); Socrata (sales to 2026-10-31; `ease_ment` no longer returned, harmless) and Suhail APIs answer in the expected shape.
- **Quarterly Riyadh refresh (no retrain, open data only, v17): `python scripts/refresh/quarterly_refresh_riyadh.py`** — no network step: MOJ deed cleaner → deals/market JSON/district features/map layer → point-in-time deed scores → size adjustment → ranges → district error → backtest/drift → tests → monitor before/after + re-baseline → deploy checklist. New open typed cells (REGA district indicators, registry) reach serving only through a retrain + `refresh_riyadh_serving_lags.py --cells-from`.
- Riyadh serving lags (`district_type_lag_map`, `city_type_lag_fallback`, `district_lag1q_std_global` in `models/riyadh_meta.json`, the #1 feature) ← `python scripts/serving_fits/refresh_riyadh_serving_lags.py --cells-from models/candidates/<run>/df.pkl` after every retrain (trainer DUMP_DF=1). Riyadh serving reads district features from `features_riyadh_v2.csv` (hub).
- Defense-deck screenshots `final/*.png` + `final/captions.json` ← `python scripts/ui_checks/capture_deck_screens.py` (then `python ../reports/build_pptx_v7.py`)

## Inference Pipeline (NYC)

```
POST /predict → feature_vector() → SpatialLookup enrichment → ThamanScorer.predict()
                                 → NTA lookup → subway/park/income → SHAP explain
                                 → adaptive_confidence() → AVM QC → response JSON
```

## i18n
- All UI strings in `frontend/shared/i18n/{en,ar}.json` (key parity tested); `shared/ui/i18n.js` `t()`.
- `setLang()` in `app/main.js` re-renders; RTL via `dir` + logical CSS properties.
- Main page CSS is one request: `/ui/app.bundle.css` (api/main.py `_CSS_BUNDLE`, concatenated from the sheets on change) — a new stylesheet for index.html goes into that list, not a `<link>`. Leaflet is self-hosted in `frontend/vendor/leaflet/`.
- NYC form: only area is required; blank age/floors/units get validated defaults in `api/unified.py` (`age_default_by_region`, type defaults).
- Decisions/deviations from the UI spec: `DECISIONS.md`; migration summary: `CHANGELOG.md`.

## Tests
```
tests/test_api.py               32 — endpoints, validation, QC block, luxury flag, security headers
tests/test_scorer.py            15 — feature names, predict, SHAP, confidence
tests/test_shap.py              14 — SHAP drivers structure, sensitivity, Riyadh
tests/test_feature_parity.py    14 — feature counts, NTA lookup, v11/v12/v22 features
tests/test_riyadh_market.py     13 — district trends, market index
tests/test_nyc_serving_skew.py  12 — NTA lookup, lags, derived features, calibration, apartment warning
tests/test_golden.py            11 — known price ranges (broad ±40%)
tests/test_distribution.py      10 — grid median, borough ordering, Riyadh range
tests/test_load.py               8 — concurrent load
tests/test_conformal.py          7 — calibrated ranges
tests/test_unified_api.py       12 — v2 unified endpoints, Riyadh villa offered, price-first explain=false, NYC example boroughs
tests/test_stack_shap.py         6 — exact stack SHAP additivity
tests/test_regression.py         6 — pinned outputs (±5%)
tests/test_accuracy_monitor.py   5 — monitor alert rules, benchmark, /health freshness
tests/test_riyadh_serving_skew.py 4 — Riyadh train/serve parity, polygon district, lag freshness, hybrid plots model
tests/test_frontend_contract.py  2 — feature labels, i18n parity
tests/test_dockerfile.py         2 — every imported module/data file is COPYed; model libs = requirements.in lock
tests/test_quarterly_refresh.py  4 — Riyadh MOJ cells reproduce the trainer rule; Riyadh refresh is open-data only; NYC rolling-sales parser; NYC refresh refuses while frozen
tests/test_ledger_guards.py     45 — one guard per docs/LEARNING_LEDGER.md entry (L-29/L-33 retired with the Suhail data)
tests/test_jeddah.py            16 — Jeddah Stack v1: endpoints, exact SHAP, coverage, batch, pins, freshness, examples in coverage, rare-size warnings
```
Sanity sweep (not a test): `python scripts/monitoring/sanity_sweep.py` — 600 random predictions vs training data.

## Data Sources
- NYC: Citywide Rolling Calendar Sales, PLUTO, ACS Census (income), NYC Open Data (311/NYPD/Parks/Schools), Overture Maps POIs, LIRR/Metro-North stations, MTA subway, Citi Bike, NYC coastline
- Riyadh UI offers apartment, villa, plot (v17: building dropped from `city_meta` property_types; the API still accepts it). Villa: no typed deeds for a holdout metric; REGA 2025 villa check 15.4%.
- Riyadh (v17): REGA sales/rent indicators, MOJ sale deeds 2020–2026 Q2 (open.data.gov.sa), GASTAT REPI, OSM POIs, RCRC open data (Riyadh Metro 94 stations, buses). No Suhail (v16 and earlier used it). New-data log: data/new_data_2026-12-09/NEW_DATA.md
