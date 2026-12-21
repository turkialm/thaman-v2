# Riyadh retrain with a time-adjusted district price (Dec 2026)

**Why.** v14 scores R² 0.77 / MedAPE 14.7% on 978 out-of-time 2026 cells, but 25.4% on 8,147 real MOJ deeds and 38.6% in
"stale" districts, where the model's same-type district lag is old (villa lags frozen since 2025Q3). The option-4 test showed a
time index helps stale districts (38.6% → 35.7%) but hurt correctly typed deals (29.9% → 30.8%) because MOJ deeds have no type.

**What changes.** One new feature group, added as an experiment flag. The production model is not touched.
1. `01_build_deals.py`: one deal table (MOJ 2020–2025 + Suhail 2025–2026), from the repo's own `riyadh_deals_2020_2026.csv` on the Mac.
2. `02_type_labeller.py`: gives each MOJ deed a type. Stage A, apartment vs not (Suhail + MOJ 2023 labels). Stage B, plot vs built (Suhail).
3. `03_time_index.py`: matched-district quarterly index per type (plot / apartment / built) × area (5 km rings × N/E/S/W),
   shrunk to the city index. MOJ → REGA → Suhail are linked through district cells seen by both, with no level jump.
4. `04_time_adjusted_features.py`: for each district × ptype × quarter, the last observed price **before** that quarter,
   moved forward with the index to q-1, plus stale quarters, index ratio, stale × ratio, momentum and year-on-year change.
   Villa and bldg share the "built" evidence.
5. `patch/05_trainer_timeadj.patch`: `EXP=timeadj` reads `TIMEADJ_CSV` and adds 7 features. `EXP=timeadjfill` also fills a missing
   district-type lag with the time-adjusted price before the city fallback.
6. `07_check_leakage.py`: rebuilds the features for each test quarter using only earlier cells. It must match the full table.

**Test (same as every Riyadh change, repo rule).**
- Configs, 3 seeds each (42, 7, 2026), CUTOFF=20261, the identical 978-cell 2026 holdout:
  `leakfix,typedfill` (reference, about 16.1% ± 0.07 on the honest 3-seed run) vs `+timeadj` vs `+timeadj,timeadjfill`.
- **Gate 1 (holdout).** The mean holdout MedAPE must beat the reference by more than the seed spread,
  and the out-of-fold MedAPE must not get worse (tolerance 0.1 point).
- **Gate 2 (real deeds).** Score the best candidate on the same 8,147 MOJ deeds (2025Q3–2026Q1), with the Mac's
  `moj_scoring/` + `fix_test/` harness, in the same way as v14:
  overall ≤ 25.4%, stale districts better than 38.6%, correctly typed deals no worse than 29.9% (tolerance 0.3).
  Also no worse on the villa check.
- A config is accepted only if it passes both gates. The result is a candidate in `models/candidates/`.
  Nothing replaces production, and nothing goes to Hugging Face or main until Turki says "deploy".
  The post-retrain steps (serving lags refresh, conformal, scatter) run only then.

**Cloud dry run (16 Dec, sample data: MOJ 2020–2025 + 15k Suhail sample).**
- 338,637 deals built. With type labels: MOJ 2023, 32.4k; Suhail, 15k.
- **Labeller, apartment vs not, on held-out MOJ 2023 Q3:** 96.5% accurate.
- **Labeller, plot vs built:** weaker. On Suhail 2026 held out, 65% accurate overall, and 77% on the 56% of deals it is confident about.
  Its predicted MOJ shares are 15% apartment / 17% built / 68% plot, against REGA's 19% / 22% / 58% for 2024Q1–2025Q1.
  So the index only uses predicted types with confidence ≥ 0.8. Recent built prices come from Suhail and REGA, which carry real types.
- **Leakage check:** passed on 4 quarters, with differences ≤ 3e-11.
- **Last observed vs time-adjusted price, as a predictor of the next district cell:**
  - 1 quarter stale: the same, because the index ends at q-1.
  - Plots 5+ quarters stale: error 57% → 32%. Built 5+: 42% → 35%. Plots 3–4: 29% → 24%.
  - 2 quarters stale: slightly worse, so the model also gets `ta_stale` to learn when to trust the adjustment.
- The real numbers need the Mac: the full 57k Suhail deals to Dec 2026, and the repo training table.

**Known limits.**
- MOJ marks villas as plots, so built types in 2020–2024 history are model guesses.
- Suhail's terms are unverified (see data_sources.md).
- REGA district cells stop at 2025Q3.
