# THAMAN Learning Ledger

Every mistake gets a root cause, a fix, a guardrail (a test in `tests/test_ledger_guards.py`) and the advantage it left behind.
No entry without a guardrail. Check "Applies elsewhere?" the same day.

## What we learned so far
- Measure before optimizing: the server already answers a warm price in 4 ms (NYC) / 9 ms (Riyadh); live latency (~500 ms) is network to the Space, not compute.
- Prompts and documents drift from the deployed models. `/metrics` and the model files are the source of truth (L-6).
- A fix found in one file must be searched for everywhere (L-1 found a second copy in the price hot path; L-9 found a layer that bypassed L-2's fix).
- A faster call is not a faster system: check what it does to other requests (L-7: the 2.5x faster SHAP path held the GIL and made price-only requests 15x slower until it was confined to callers who wait for it).
- Measure the user's path, not the function: a server step hidden behind a network round trip gains nothing (L-10).
- Prove training is reproducible before comparing experiments: seed-to-seed and run-to-run noise (±0.4 pp) was as large as most "gains" (L-11). Every experiment now runs 3 seeds.
- Some targets are properties of the data, not the model: PRD > 1.03 comes from sorting on noisy sale prices; predictions are unbiased given the estimate (L-13). The worst NYC misses are non-market sales (L-14).
- Phase 4: the serving fits are the part that learns, and quarterly is the right cadence: walk-forward, a monthly refit beats quarterly by 0.1 pp (NYC) and 0.4 pp (Riyadh, mostly one early month). Any score made "today" for a past sale can see the future through lookup tables, not only through the model (L-19). Alarm on error, explain with inputs (L-20).
- Phase 3: measure before simplifying. Defaulting NYC age/floors/units looked risky but cost 0.19 pp; the CSS bundle looked like a win but changed nothing, while the layout-shift fix (found by recording shifts, not by guessing) did.
- Phase 2 feature families on Riyadh's district aggregates: fixing how missing lags are filled helps (−0.7 pp); shrinking or spatially smoothing lags hurts — the district × type lag is already the strongest signal.

---

### L-1: Thread-unsafe warning suppression on the request path
- Date / phase: 2026-12-11, audit; second copy found in Phase 0
- What happened: pytest showed `X does not have valid feature names` from `tests/test_load.py::test_concurrent_requests_no_errors`, although the code suppressed it.
- Root cause: `warnings.catch_warnings()` swaps the process-wide filter list. Concurrent threads restore each other's filters, so suppression leaks (and can drop unrelated filters). It was used in `models/stack_shap.py` (SHAP) and `models/scorer.py::_lgb_predict` (every price).
- Fix: call `model.booster_.predict(X)`, which skips the sklearn feature-name check and uses the same best iteration. Proven identical: max abs diff 0.0 on 2,000 random rows per city. Commits 188f098 (SHAP), Phase 0 (scorer).
- Guardrail: `test_L1_no_catch_warnings_on_the_request_path` (AST scan of `api/` and `models/`).
- Advantage gained: thread-safe, and the LightGBM call skips sklearn input validation on every request.
- Applies elsewhere?: searched all serving code; both copies removed. Training scripts are single-threaded, not affected.

### L-2: Map layer shipped 15-decimal coordinates
- Date / phase: 2026-12-11, audit
- What happened: `/layers/nta` was 644 KB raw / 160 KB gzipped, the page's slowest request (2–3.5 s live; server time 0.7 s, the rest transfer).
- Root cause: GeoJSON serialized at full float precision (15 decimals ≈ nanometres) with pretty separators; nobody measured payload size.
- Fix: coordinates at 5 decimals (~1 m), property floats at 4, compact JSON → 441 KB / 85 KB gzipped, live 1.3 s. All 262 neighbourhoods and property values unchanged. Commit 188f098.
- Guardrail: `test_L2_L9_map_layers_are_compact` (size cap, ≤ 5 decimals, UTF-8 Arabic; all three layers).
- Advantage gained: largest UI request halved.
- Applies elsewhere?: yes, see L-9 (district and listings layers, Phase 1).

### L-3: Price-first placeholder crashed the result card
- Date / phase: 2026-12-10, price-first UI
- What happened: after the price-first change the result card stayed blank with "1 argument required".
- Root cause: `chart.animate()` ran on the plain placeholder div, whose `animate` is the Web Animations API (needs keyframes), not the chart's method.
- Fix: skip animation for `.th-shap-pending`; animate once the real chart replaces it.
- Guardrail: `test_L3_pending_explanation_placeholder_is_never_animated`.
- Advantage gained: price appears first (NYC live ~1,280 → ~580 ms to price), explanation fills in after.
- Applies elsewhere?: report.js renders from completed results only; not affected.

### L-4: Lint scope missed files; an auto-fix changed behaviour
- Date / phase: 2026-12-10 / 2026-12-11
- What happened: `ruff --fix` rewrote a loop into `for d, lbl ...` while the body still used `i`; later a full-repo run found 7 findings outside the folders that had been linted.
- Root cause: lint ran on a hand-picked folder list; auto-fixes were applied without reading them.
- Fix: loop restored; ruff runs on `.`; unsafe fixes are never applied automatically.
- Guardrail: `test_L4_ruff_clean_over_the_whole_repo`.
- Advantage gained: one lint scope for the whole repo, enforced by the test suite.
- Applies elsewhere?: `ruff.toml` excludes only archive/notebook folders.

### L-5: Slim Docker image lacked OpenMP
- Date / phase: 2026-12-10, Python 3.12 slim image
- What happened: the container failed to import LightGBM (`libgomp.so.1` not found).
- Root cause: `python:3.12-slim` drops system libraries that the full image has; LightGBM/XGBoost link OpenMP.
- Fix: `apt-get install libgomp1`. Image 809 → 468 MB, predictions identical on 7 base models × 1,000 rows.
- Guardrail: `test_L5_slim_image_installs_openmp`.
- Advantage gained: smaller image, faster build and pull.
- Applies elsewhere?: CatBoost bundles its own runtime; no other native deps.

### L-6: Stale numbers in plans and docs
- Date / phase: 2026-12-11, Phase 0
- What happened: the upgrade brief assumed Riyadh v11 (140 features, 15.56%) and a dead LightGBM learner (weight 0.002). Deployed: Riyadh v14, 149 features, holdout 15.45%, Ridge weights XGB 0.31 / LGB 0.25 / CatBoost 0.45.
- Root cause: numbers copied between reports instead of read from the served model.
- Fix: Phase 0 metrics are read from `/metrics` and the model files.
- Guardrail: `test_L6_served_metrics_match_the_loaded_models`.
- Advantage gained: one source of truth for every reported metric.
- Applies elsewhere?: `docs/PROJECT_STATUS.md` and older reports may still quote old numbers (not edited: report work is out of scope).

### L-7: Faster SHAP path stalled every other request
- Date / phase: 2026-12-11, Phase 1
- What happened: NYC CatBoost explanations moved to shap's C++ TreeSHAP on the exported trees (145 → 57 ms, max abs diff 6e-10). Right after, NYC price-only p50 went 4 → 63 ms.
- Root cause: shap's C++ holds the GIL for the whole call; CatBoost's own ShapValues releases it. Each price-only request starts a background explanation, which now blocked the next request's Python code. A first gate (one fast call at a time) still gave 4-concurrent-caller p95 325 ms vs 265 ms, because one GIL-holding call stalls all the others.
- Fix: background prefetches keep CatBoost's GIL-free path (they finish inside the ~500 ms network round trip anyway); the fast path runs only when it is the sole explanation in flight. Results: single direct explanation 177 → 84 ms; price-only 3.6 ms; UI flow unchanged; 4 concurrent explanation callers p95 286 vs 265 ms.
- Guardrail: `test_L7_fast_catboost_shap_equals_catboost_and_skips_background` (values equal CatBoost's for both cities incl. NaN rows; background path stays native).
- Advantage gained: the API's explanation call is 2.1x faster, and the export is cached by model content (test suite 56 → 30 s, as every app start reused it).
- Applies elsewhere?: XGBoost and LightGBM SHAP release the GIL (unchanged). Riyadh CatBoost 6 → 1.8 ms.

### L-8: Baked hub files could go stale
- Date / phase: 2026-12-11, Phase 1
- What happened: baking the 26 hub files (300 MB) into the image cuts container start → first prediction from 29.4 s to 6.4 s (local Docker), but a later hub upload would no longer reach the Space on restart, and Docker would reuse its cached download layer.
- Root cause: build-time downloads are cached by the Dockerfile line, not by hub content.
- Fix: `download_models.HUB_REVISION` pins the hub commit; the download layer is rebuilt whenever that file changes; both refresh checklists now say to move the pin after a hub upload.
- Guardrail: `test_L8_baked_hub_revision_is_current` (pin equals hub head, every file exists at the pin; skipped offline).
- Advantage gained: reproducible builds (the image names the exact model revision) and a 4.6x faster cold start.
- Applies elsewhere?: requirements are already pinned by the uv lock (test_dockerfile).

### L-9: The district layer bypassed the compactor
- Date / phase: 2026-12-11, Phase 1
- What happened: after moving the L-2 fix into a shared `_compact_geojson`, `/layers/district` was byte-identical (290 KB).
- Root cause: `_build_district_geojson` returns the polygon file's text unchanged when the file exists; only its fallback path was compacted.
- Fix: parse and compact the file too: 77 → 38 KB gzipped. Listings: 97 → 78 KB (Arabic as UTF-8 instead of \u escapes). Same features and fields; coordinates within 5e-6°.
- Guardrail: `test_L2_L9_map_layers_are_compact` runs on every layer.
- Advantage gained: map layers total 259 → 201 KB gzipped.
- Applies elsewhere?: heatmap layers are small JSON (4 and 8 KB) and already use UTF-8.

### L-10: Riyadh price-first would have been slower
- Date / phase: 2026-12-11, Phase 1 (a Phase 0 proposal, rejected by measurement)
- What happened: Phase 0 proposed making Riyadh honour `explain=false`. After L-7 Riyadh's whole response including its explanation takes 4.5 ms; deferring it would make the UI wait for a second ~500 ms round trip.
- Root cause: the proposal looked at server time only, not at the user's path.
- Fix: not changed; Riyadh explains inline.
- Guardrail: `test_L10_riyadh_explains_inline_even_when_price_first`.
- Advantage gained: one request per Riyadh estimate.
- Applies elsewhere?: NYC keeps price-first: its explanation (84–145 ms) is worth hiding.

### L-11: Riyadh training was not reproducible
- Date / phase: 2026-12-11, Phase 2
- What happened: retraining the v14 recipe on identical data gave holdout MedAPE 16.65, 15.83, 16.17% (v14 itself: 15.45%).
- Root cause: (1) rows arrive in polars group_by order, which is arbitrary, so GroupKFold folds and training order changed every run; (2) appended Suhail and gap-fill rows copy static district features from a "latest row per district" picked by an unstable sort on quarter_id alone, so with several types in the last quarter the copied `district_type_encoded` changed run to run (the same code existed twice).
- Fix: one `_district_template` with a fully keyed stable sort (both call sites); the table is sorted on fixed keys before the split; `SEED` env. Two runs now give byte-identical features and predictions.
- Guardrail: `test_L11_riyadh_training_is_order_deterministic`.
- Advantage gained: experiments are comparable; v14's 15.45% is now known to be a favourable draw (honest baseline 16.14% ± 0.07 over 3 seeds).
- Applies elsewhere?: NYC trainer is frozen (no retrain); its CSV input is read in file order.

### L-12: Holdout leaked into a fill value
- Date / phase: 2026-12-11, Phase 2
- What happened: missing district × type lags were filled with the median SAR/m² of all rows, holdout quarters included.
- Root cause: a global statistic computed before the time split.
- Fix: `EXP=leakfix` computes it on training quarters only (neutral: 16.14 → 16.09%); part of the accepted recipe for the next retrain.
- Guardrail: `test_L12_fill_median_has_no_holdout_leak_flag`.
- Advantage gained: leak-free recipe; together with `typedfill` (same-type city lag instead of the district's all-type median) the holdout improves 16.14 → 15.42% over 3 seeds.
- Applies elsewhere?: the trainer's other fills (district std median) also use all rows; to fix in the same recipe change.

### L-13: PRD target is not reachable by recalibration
- Date / phase: 2026-12-11, Phase 2
- What happened: out of time, PRD is 1.12 (NYC) and 1.13 (Riyadh) vs the 0.98–1.03 target. A fitted de-regression (log y on log p) made MedAPE and PRD worse in both cities.
- Root cause: the fitted slope is below 1 (0.91 / 0.93); median ratio by predicted-price quartile is flat (0.95–1.02), by sale-price quartile it is 1.18 → 0.87. PRD measured on noisy sale prices is regressive even for an unbiased model.
- Fix: none to the model; the scoreboard reports both views.
- Guardrail: `test_L13_scoreboard_iaao_formulas`; rejected rows in docs/EXPERIMENTS.csv.
- Advantage gained: an evidence-backed answer for "why PRD > 1.03" instead of a change that would cost accuracy.
- Applies elsewhere?: yes, both cities (same pattern).

### L-14: The worst NYC misses are non-market sales
- Date / phase: 2026-12-11, Phase 2
- What happened: all 200 worst NYC building misses (Jul–Oct 2026) are over-predictions: median sale $238k vs prediction $1.02M. Sales under $300k are 2.2% of sales and MedAPE 220–1,060%; above $300k MedAPE is 15.3%.
- Root cause: family transfers, distressed and partial-interest deeds recorded as sales; NYC data has no arm's-length flag.
- Fix: none to the model; MedAPE (robust) stays the headline; the scoreboard and monitor do not use means.
- Guardrail: covered by `test_L13_scoreboard_iaao_formulas` (median-based metrics).
- Advantage gained: no effort wasted on "fixing" Manhattan/low tiers against non-market labels.
- Applies elsewhere?: Riyadh deals already use the IAAO 1.5×IQR trim; an NYC trim would make the two cities' numbers comparable (candidate for the scoreboard).

### L-15: NYC asked for inputs it barely needs
- Date / phase: 2026-12-11, Phase 3
- What happened: a NYC estimate required 6 inputs (location, type, area, age, floors, units); Riyadh needed 3.
- Root cause: the form mirrored the model's inputs, not their value. Tested on 1,499 unseen Jul–Oct 2026 building sales: real values 16.58% MedAPE; floors+units from type defaults 16.51%; age = borough median (pre-2026 sales) 16.91%; all three defaulted 16.77%.
- Fix: area is the only required field; age/floors/units moved under "More details"; the unified endpoint fills the validated defaults (legacy `/predict` unchanged). The Nearby card shows 3 rows, the other 16 behind "Show all".
- Guardrail: `test_L15_nyc_estimate_needs_only_location_type_area`.
- Advantage gained: both cities: map tap + area + Estimate (or 1 click on an example) → price.
- Applies elsewhere?: Riyadh already had 3 inputs.

### L-16: The last render-blocking request was a CDN stylesheet
- Date / phase: 2026-12-11, Phase 3
- What happened: Lighthouse mobile 74/79, LCP 4.9/4.0 s; Leaflet's JS and CSS came from unpkg (render-blocking, own DNS + TLS).
- Root cause: third-party assets on the critical path.
- Fix: Leaflet JS deferred and self-hosted (byte-identical to the published SRI hash), its CSS folded into one `/ui/app.bundle.css` with the 11 local sheets and the font faces (rebuilt from sources on change), tile preconnect. Finished pages are pixel-identical (4 mobile + 4 desktop views).
- Guardrail: `test_L16_main_page_has_one_blocking_stylesheet_and_no_cdn` (single sheet, every source in the bundle, absolute font urls, Leaflet hash).
- Advantage gained: FCP 2.6 → 1.4–1.9 s; no CDN dependency for the app shell. Honest note: the bundle alone moved the score by nothing measurable; deferring Leaflet did.
- Applies elsewhere?: other pages (charts, batch) do not use Leaflet.

### L-17: Every load shifted the page
- Date / phase: 2026-12-11, Phase 3
- What happened: CLS 0.117 (Lighthouse), above the 0.1 "good" limit.
- Root cause (recorded with a layout-shift observer, per viewport): on phones the two-row top bar is rendered by JS, so the map area dropped 114 px; on desktop the empty form card painted first and the intro card then pushed it down 373 px.
- Fix: `main` pinned to grid row 2 and row 1 reserved at the bar's measured height (114 px touch / 100 px mouse); `#form:empty` hidden; a same-height intro placeholder while the city loads.
- Guardrail: `test_L17_L18_no_load_shift_and_touch_pills_grow`.
- Advantage gained: CLS 0.117 → 0–0.006 in all 12 views (3 viewports × 2 cities × 2 languages); finished pages unchanged.
- Applies elsewhere?: city switch reuses the same placeholders.

### L-18: Bigger touch targets broke the pills
- Date / phase: 2026-12-11, Phase 3
- What happened: after forcing 44 px buttons on touch screens, the active language button overflowed its pill and the city switch text sat low.
- Root cause: the pills had fixed heights (32/36 px), and the layout sheet loaded after the controls sheet overrode the language buttons (equal specificity).
- Fix: touch rules prefixed with `html` (specificity), pills `block-size: auto` on touch; checked on screenshots.
- Guardrail: `test_L17_L18_no_load_shift_and_touch_pills_grow`.
- Advantage gained: 56 of 58 controls ≥ 44 px on phones (the 2 left are Leaflet's inline attribution links, exempt); mouse layouts unchanged.
- Applies elsewhere?: any future fixed-height container of touch controls.

### L-19: Riyadh "out of time" deal scores looked ahead
- Date / phase: 2026-12-11, Phase 4
- What happened: every Riyadh deal-level number (scoreboard, size adjustment check, range fits) used deals scored by today's API. Its district×type lag map (the #1 feature, last quarter's district median) is as of 2026 Q4, so a 2026 Q2 deal was priced with medians from 2026 Q2–Q4 that include the deal itself.
- Root cause: the model was out of time, but a serving lookup table was not. Nobody checked the as-of date of the lookups against the deal date.
- Fix: `scripts/serving_fits/score_riyadh_deals_pit.py` re-scores each quarter's deals with the lag map rebuilt from earlier quarters only (`build(asof=previous quarter)`, asserted); backtest, scoreboard and drift report read it. Scoreboard Riyadh also refits the size adjustment before its split (was fitted on all months).
- Numbers (same 1,777 H2-2026 deals): Riyadh MedAPE 19.1 → 20.2% honest; plots 15.8 → 16.5%, plot range coverage 72 → 74.5%. Raw model per quarter was 1–4 pp optimistic. Served ranges still cover 81.7% on honest scores. Refitting the served size adjustment on honest scores: less bias (1.05 → 0.98) but worse MedAPE on 3 of 3 splits (+0.5 to +1.3 pp) → rejected, served fit kept.
- Guardrail: `test_L19_riyadh_learning_reports_use_point_in_time_scores`.
- Advantage gained: Riyadh numbers are honest; the refresh now writes the point-in-time file every quarter.
- Applies elsewhere?: the weekly monitor's Riyadh benchmark also uses today's lags on past sales: read it as a break detector, not an accuracy figure. NYC scores use NTA lags from training data (pre-2026), no look-ahead.

### L-20: The first drift report alarmed on everything
- Date / phase: 2026-12-11, Phase 4
- What happened: first run raised 41 alerts: NYC building-class PSI 0.7 every month, Riyadh district PSI > 1 every month.
- Root cause: (1) NYC reference = all 2025 building sales, while the scored 2026 sales pass the serving selection (served types, $100k–30M, floors) → a selection difference, not drift. (2) Alerting on input PSI: Riyadh's deal mix moves every quarter (new east-side projects) while the served bias stays within ±3%.
- Fix: reference passes the same selection (NYC PSI now ≤ 0.09); alerts only on the served pipeline's walk-forward bias (> 10% in the last 3 months) or trend (> 1.5 pp/month); PSI shown to explain an alert. Also the backtest's leak assert fired on empty history (Feb–Apr have no earlier data): months start at the first quarterly refit.
- Guardrail: `test_L20_walk_forward_is_strict_and_drift_alerts_on_error_not_mix`.
- Advantage gained: 0 alerts now in both cities; the report's exit code means "act".
- Applies elsewhere?: any new monitor: compare like with like before alarming.

### L-21: A NYC click showed nothing for half a second
- Date / phase: 2026-12-11, Phase 5 (found while measuring the final contract)
- What happened: live, click → first visible feedback was 493 ms median, 2.5 s max for NYC (Riyadh 8 ms); the contract says ≤ 100 ms.
- Root cause: `setLocation` awaited `covers()` (city outline + NTA polygons, ~145 KB) before drawing anything; on a fresh live load those downloads were still in flight. Locally they are instant, so Phase 3 never saw it: we had measured clicks only on localhost.
- Fix: the pin is placed (and the example click shows the loading card) before the coverage check; an out-of-coverage tap still shows the warning, removes the pin and calls no API (checked).
- Guardrail: `test_L21_click_shows_feedback_before_the_coverage_check`.
- Advantage gained: click → feedback 1–2 ms in both cities (and on a throttled 400 ms network).
- Applies elsewhere?: measure user timings on the live site, not only localhost.

### L-22: Background explanations slowed the user's explanation
- Date / phase: 2026-12-11, after Phase 5 (contract miss: NYC explanation p95 212 ms > 120)
- What happened: explanation requests alone ran p95 66 ms; after a burst of price-only requests p95 was 212 ms.
- Root cause (per-model timing): every price-only request starts a background prefetch (CatBoost's own GIL-free path, ~190 ms). Those prefetches counted as "explanations in flight", so a user's explanation saw two in flight and also took the 183 ms path; they also filled the shared 4-worker per-model pool ahead of it.
- Fix: background prefetches have their own pool and are not counted; the fast path is chosen on foreground explanations only (the GIL rule from Phase 1 still protects concurrent users).
- Guardrail: `test_L22_background_explanations_never_slow_a_user_explanation`.
- Advantage gained: NYC explanation p95 212 → 83 ms (p50 66 → 77 ms) on the Phase 5 benchmark; contract target ≤ 120 ms met.
- Applies elsewhere?: any priority split: background work must not share the queue or the admission counter of foreground work.

### L-23: Bulk sales made Riyadh plot ranges too narrow
- Date / phase: 2026-12-11, after Phase 5 (contract miss: plot range coverage)
- What happened: on later plot deals the 80% range covered 67% (cheap tier 60%).
- Root cause: (1) ranges were calibrated on look-ahead scores (rule 1, L-19); (2) 77% of 2025 Q4 plot deals were bulk subdivision batches (e.g. 127 identical deeds in Al-Farouq on one day), each counted as a separate sale with the same small error, so plots looked predictable; (3) plot errors keep widening (80th pct |log err| 0.29 in 2025 Q4 → 0.4–0.6 in 2026).
- Fix (each step measured on the same later distinct deals, 3 splits): point-in-time calibration (66 → 72%), bulk batches counted once (`market_deals`, shared by ranges, backtest, scoreboard; → 75%), plots calibrated at 85% nominal (`ALPHA_BY_TYPE`, → 83%: 80.5 / 85.7 / 82.9). Served size adjustment unchanged (fitting it without bulk deals was worse: plot MedAPE 21.2 → 24.2%).
- Cost, said plainly: plot ranges are wider (cheap plots ±66% → ±123%); the old width was flattered by the bulk deals. Reported Riyadh MedAPE rises (scoreboard 20.2 → 21.9%, plots 16.5 → 22.0%) because the easy bulk deeds no longer count many times: evaluation set changed, model unchanged.
- Guardrail: `test_L23_riyadh_ranges_count_bulk_sales_once_and_widen_plots`.
- Advantage gained: plot ranges now hold about what they promise; the cheap tier went 60 → 78%.
- Applies elsewhere?: NYC already drops bulk deeds (≥ 3 units on one price). Any new deal source: collapse batches before calibrating or scoring.

### L-24: Riyadh apartment ranges were too wide
- Date / phase: 2026-12-12 (contract: coverage 78–82% per type)
- What happened: the 80% apartment range covered ~89% of later apartment deals (91.6 / 88.1 / 87.0 on 3 splits): ranges wider than needed.
- Root cause: the mirror of L-23: apartment errors keep shrinking (80th pct |log err| 0.46 in 2025 Q3 → 0.30 in 2026 Q3–Q4), so a table built on the past is too cautious. Faster forgetting (rho 0.65 / 0.45) did not fix it (86–88%).
- Fix: apartments calibrated at 75% nominal (`ALPHA_BY_TYPE`) → 82.7% on later deals (81.9 / 85.1 / 81.2); served apartment ranges ±38–51% → ±33–45%.
- Guardrail: extended `test_L23_riyadh_ranges_count_bulk_sales_once_and_widen_plots` (`ALPHA_BY_TYPE` pinned).
- Advantage gained: narrower, still honest apartment ranges. Caveat: 69–238 apartment test deals per split (±3–5 pp noise); recheck after the Feb 2027 refresh.
- Applies elsewhere?: per-type levels are a drift patch; when the quarterly drift report shows a type's error trend reversing, revisit `ALPHA_BY_TYPE`.

### L-25: Riyadh deal sample changed on every refresh
- Date / phase: 2026-12-12, refresh trial run (`quarterly_refresh_riyadh.py --skip-fetch`, outputs snapshotted and restored)
- What happened: with no new data, the refresh still rewrote `conformal_riyadh.json`; small tiers moved up to 10 pts (plot >6k ±61 → ±47%, building >6k ±77 → ±83%).
- Root cause: step 1 re-sorts the deal history with pandas' default (unstable) sort. Deals on the same date came back in a different order (7% of rows), and `sample(random_state=42)` picks rows by position, so the same seed drew other deals. `build_riyadh_deals.py` had the same sort.
- Fix: `draw_sample()` sorts on a content key before sampling; both date sorts are `kind="stable"`. Proven: two fits, the second on a shuffled history, give byte-identical ranges and scores. Overall coverage on later deals unchanged (83.4% → 83.4%); deployed ranges kept, the Feb 2027 refresh refits them.
- Guardrail: `test_L25_riyadh_deal_sample_does_not_depend_on_row_order`.
- Advantage gained: a refresh now changes ranges only when the data changes. Also shows the small-tier quantiles (plot >6k, building >6k) carry ±5–15 pt sampling noise: don't read changes there below that.
- Applies elsewhere?: `fit_conformal_nyc.py` also samples by position, but the NYC refresh only appends to `sales_geocoded.csv` (no re-sort), so old rows keep their order (12-10 dry run: NYC ranges ±0.001). `build_monitor_benchmark.py --rebaseline` keeps the pinned cases, so no redraw there.

### L-26: Same request, different co-op price on localhost and the Space
- Date / phase: 2026-12-12, post-deploy pin sweep (first time all six regression pins were checked live, not only NYC A1)
- What happened: the Manhattan D4 pin priced 367,141 locally and 399,313 live (+8.8%) from the same `nyc_unit_comps.json`. The other five pins matched.
- Root cause: `m_near` is the median of the 10 nearest unit sales. Here the 10th and 11th sales sit at the same distance (390.88 m) with log prices 12.61 vs 12.87; `cKDTree.query` breaks such ties differently on arm64 (Mac) and x86 (Space). Unit sales share building coordinates, so ties are common.
- Fix: `_nearest_k_stable()` fetches every point at the k-th distance and orders by (distance, row index). Local D4 stays 367,141 (pin unchanged); unit benchmark 15.40 → 14.86% MedAPE locally (tie cases now resolved by one rule), coverage unchanged 86.7%; baseline re-scored.
- Guardrail: `test_L26_nearest_comparables_break_ties_by_row_not_platform`; deploy checks now sweep all regression pins live.
- Advantage gained: localhost results now predict the Space for apartments; the live monitor and local tests measure the same thing.
- Applies elsewhere?: `build_nyc_unit_comps.py` `near_median` uses the same query offline (one machine, so self-consistent; ranges are statistical, tie choice immaterial). Other KD-tree uses in serving: `spatial.py` uses distances only (tie-proof); `/nearby` (k comps) may list tied comps in a different order: display only, not fixed. My first claim here, that the building lookup's ties were harmless, was wrong: see L-27.

### L-27: Localhost and the Space disagreed on 101 of 300 NYC benchmark cases
- Date / phase: 2026-12-12, follow-up to L-26 (per-case diff of all 300 NYC benchmark cases, local vs live, not just the averages)
- What happened: the averages looked close (NYC 18.64 vs 17.76%), but 101 cases differed, some by ±60–70%. Live was self-consistent (3 repeats identical).
- Root cause, two independent ones:
  1. `models/luxury_model.json` (blended into prices ≥ $2.5M) and `models/xgboost_model.json` (used by `explain()`) on the hub were not the local copies. Every NYC serving fit (market calibration, ranges, pins, benchmark baseline) was made locally, so the Space applied them to a different luxury model. 24 other hub files matched.
  2. The unit-comps table files some buildings twice under two address spellings ("245 EAST 54 STREET" with 2 sales / "...54TH STREET" with 26) at identical coordinates; the nearest-building pick broke that tie by cKDTree order, which differs between arm64 and x86. 26% of H2 2026 unit sales hit such a tie.
- Fix: (1) A/B on 8,237 unseen Feb–Oct 2026 sales: local luxury 38.05% vs hub 38.52% MedAPE on predictions ≥ $2.5M (all rows 15.84 vs 15.88%), so the local copies went to the hub (commit a8e06ee, `HUB_REVISION` bumped). (2) Nearest same-family building within 35 m, ties to the record with most sales, then lowest row. A/B on 9,751 H2 2026 unit sales: most sales 19.36%, lowest row 20.41%, fewest 20.37% (the in-sample building medians favour small buildings, so the win is not leakage). Benchmark re-scored.
- Guardrail: `test_L27_local_files_match_the_hub_and_building_ties_prefer_evidence`: `models/hub_manifest.json` (← `scripts/deploy/hub_manifest.py`) holds the hub sha256 of every `download_models.FILES` entry; local copies must hash to it.
- Advantage gained: localhost is now the Space for NYC; the monitor's live-vs-baseline comparison is meaningful again. Deploy verification now diffs per case, not averages.
- Applies elsewhere?: `build_nyc_unit_comps.py` keys buildings by raw address; normalising spellings ("54 STREET" = "54TH STREET") would merge the duplicate records and pool their sales: a serving-fit change for the next refresh, measured first. Riyadh: all hub files matched; benchmark identical local vs live.

### L-28: Riyadh "medium" buildings had more error than "low" ones
- Date / phase: 2026-12-12, check 2 after the L-23/L-24 range changes
- What happened: on unseen deals (point-in-time scores, bulk once; splits 2026-05/07/09) buildings labelled medium had 25.3 / 26.1% MedAPE vs low 23.9 / 21.2%. No Riyadh deal is ever "high".
- Root cause: the label reads the range width, and building tiers sit either side of the 1.05 cut (3k–6k ±64%, <3k ±66%), so the label tracked price tier, not error. Building tiers do not differ in real error; plot tiers do (cheap plots 41–49% vs 17–18%).
- Fix: the server sends `confidence_width` (unified `label_width`): the type-level width for apartments, buildings and villas, the tier-level width for plots. The UI reads it instead of the displayed range; cut-offs and ranges unchanged. Rules compared on the 3 splits (inversions = a more confident label with more error, overall + within type): current width 3; type|tier past median error 4; type|lag 0 but hides cheap plots in "medium"; type-level width for buildings only 1; **tiers for plots only 0**, medium vs low 16.4/23.9, 17.1/27.2, 16.4/25.9% (was 22.6/22.8, 19.0/27.3, 18.6/25.9). "No district lag → low" added nothing (dropped). Scripts: `scripts/experiments/riyadh_label_{features,rules}.py`.
- Guardrail: `test_L28_riyadh_label_ignores_price_tier_except_for_plots`.
- Advantage gained: the label now means the same thing out of time on every split. Honest consequence: apartments read "medium", buildings "low", plots by price; no "high" until Riyadh errors shrink below ±30%.
- Applies elsewhere?: NYC labels are ordered (12-09 check) and untouched (`label_width` is null). Recheck the Riyadh rule after each refresh: `python scripts/experiments/riyadh_label_features.py /tmp/lab.pkl && python scripts/experiments/riyadh_label_rules.py /tmp/lab.pkl`.

### L-29: Suhail labels dropped apartments and froze villa prices
- Date / phase: 2026-12-12, Saudi data review (Riyadh focus)
- What happened: (1) Suhail relabelled apartments mid-2026; "شقة سكني" (525 deals, 46% of 2026 Q2 apartments) was not in the refresh's type map, so those deals never reached the district × type medians. (2) Suhail labels only 3 deals ever as villa; since the switch from MOJ (2025 Q4) the villa cells got no new rows, so every served villa used district prices frozen at 2025 Q3.
- Root cause: the type map was written for MOJ labels and checked once (it reproduced the trainer's rows), never against new Suhail labels per quarter. Registry data (Suhail, Xmap) files villas as "مبنى سكني" (residential building): median 250 m², ~0.9M SAR, 4,100–4,700 SAR/m² = the MOJ villa level; the model saw ~13 building rows vs ~2,000 villa rows in training.
- Fix: a serving-only medians table `riyadh_district_type_quarter_medians_serving.csv` (quarterly refresh `SERVING_EXTRA` / `SERVING_ALSO`): "شقة سكني" counts as apartment; residential buildings also feed villa cells with ≥ 10 deeds (thin cells gave villa prices below land, e.g. 1,040 vs 7,219). The lag builder reads it; the trainer table and its 2026 holdout are unchanged. Point-in-time A/B on the same deals: apartments 21.83 → 20.86% MedAPE (2026 Q3 23.1 → 20.5%); residential buildings scored as villa 29.40 → 29.06% (2026 Q3–Q4 28.3 → 27.0%; P90 67.5 → 70.0%, min deeds 3/10/20 equal within 0.5 pp).
- Guardrail: `test_L29_suhail_relabels_reach_serving_lags_not_the_trainer_table` (retired 2026-12-18 with the Suhail data, L-41).
- Advantage gained: villas are priced from current district data again; apartments regain a quarter of evidence. The quarterly refresh prints both medians tables.
- Applies elsewhere?: "دور" (floor of a villa sold as a unit, 1,221 deals, median 160 m², 0.955× apartment and 1.09× building SAR/m² in the same district-quarter) tested the same way and rejected: as apartment evidence 20.86 → 22.01% (worse in every affected quarter), as building evidence 30.44 → 30.44% (worse in 3 of 4 quarters). Left unmapped; recheck when it has more history. Feb 2027 retrain: decide via the candidate harness whether to train on the serving labels (the holdout would change: record it as a new baseline).

### L-30: Half of Riyadh's districts priced from frozen data, unseen by the monitor
- Date / phase: 2026-12-12, policy-shock error check (Riyadh focus)
- What happened: 87 of 163 training districts (Al-Olaya, Al-Malaz, Al-Wurud, King Fahd, Hittin, Al-Nakhil, ...) have no Suhail deals at all (**correction, L-33: our scraper's ID range missed them; the registry does cover them**), and MOJ open data stopped covering Riyadh city in 2026 Q3. Their district × type lags (the #1 feature) stay at ≤ 2025 Q3; 272 of 479 cells are > 2 quarters old. The monitor never noticed: its benchmark samples Suhail deals, so only 3 of 150 cases sit in stale cells.
- Root cause: freshness was checked per table (`data_freshness` = latest quarter anywhere), not per district cell; the benchmark has the same selection as the data that stayed fresh (rule 3: compare only data that went through the same selection, here the reverse).
- Measured: on Suhail districts, lags frozen at 2025 Q3 vs fresh on the same 3,887 point-in-time deals: MedAPE 32.91 vs 28.61% (9 pp by 2026 Q4), building range coverage 72 vs 81%. Carrying frozen cells forward by the district's pooled residential trend (what untyped MOJ could give) did not help: 32.97 / 32.94% (plain / size-banded) → rejected.
- Fix: cells whose last quarter is > 2 quarters before the map's latest get a wider range (q × 1.15 apartment, 1.25 building/villa, 1.05 plot; fitted on 2026 Q1–Q2, test Q3–Q4 building coverage 71.8 → 80.2% vs fresh 80.6%) and the warning `RIYADH_STALE_DISTRICT` with the cell's last quarter (UI label → low). Prices unchanged; pins and monitor unchanged.
- Guardrail: `test_L30_stale_district_lags_warn_and_widen`.
- Advantage gained: users in the 87 districts see that the estimate uses old prices and get an honest range.
- Applies elsewhere?: the real fix is typed recent data for these districts (REGA district × type indicators behind Nafath, or registry rollout; the quarterly refresh picks them up automatically). A missing cell (no district data for the type) falls back to the city level and is not flagged. NYC: per-NTA lags could go stale the same way; check before trusting `data_freshness`.

### L-31: No district price for the type, no warning
- Date / phase: 2026-12-12, follow-up to L-30
- What happened: when a district has no lag for the requested type (e.g. Al-Olaya buildings), the model gets the Riyadh-wide type price and the response looked as confident as any other. L-30 explicitly left this case unflagged.
- Measured (point-in-time deals, bulk once, served size adjustment): buildings without a cell 492 deals, MedAPE 32.9 vs 25.5% with a cell, range coverage 68.7 vs 81.3%; apartments (13) and plots (64) without a cell sell 46% and 76% above the prediction (city price too low for those districts), coverage 8 / 55%.
- Fix: warning `RIYADH_NO_DISTRICT_TYPE` (en/ar) and the L-30 range factor. Building factor checked over time: fitted 1.30 on deals before 2026-04, 1.25 gives 83.3% on later deals (n = 30; most missing building cells have filled since). Prices unchanged.
- Guardrail: `test_L31_missing_district_type_price_warns_and_widens`.
- Advantage gained: every Riyadh estimate without current district × type evidence now says so.
- Applies elsewhere?: apartment and plot fallbacks are biased low, which no range factor fixes: next experiment is a better fallback (the district's other-type lag × the city type ratio), point-in-time A/B on the same deals.

### L-32: Missing plot prices fell back to the city level
- Date / phase: 2026-12-12, follow-up to L-31
- What happened: with no district plot lag the model got the Riyadh-wide plot price; those deals sold 87% above the prediction (point in time, 60 deals, 15 districts).
- Experiment (point-in-time, same 570 no-cell deals, maps as of the quarter before each deal): (A) district's other-type lags × city median type ratio, (B) median of the 3 nearest districts with the type. MedAPE city / A / B: plots 86.6 / **60.0** / 67.5; buildings 33.1 / 32.4 / 35.3 (A changes 6% of deals, 7 districts better, 9 worse); apartments 45.8 / 70.6 / 19.5 (n = 13, 5 districts: too few to adopt B).
- Fix: plots only use A (`_riyadh_type_ratio_fill`, computed in the API from the served lag map; no hub change). Plot gain holds in every quarter (2025 Q3 93 → 57%, Q4 89 → 51%, 2026 Q1 49 → 35%, Q3 95 → 88%), 11 of 15 districts better, P90 230 → 142%. Served path reproduces the experiment on 60 of 60 deals. Warning and wide range (L-31) stay: error is still ~60%.
- Guardrail: `test_L32_missing_plot_price_comes_from_district_type_ratios`.
- Advantage gained: plot estimates in districts without plot evidence move toward the district's level. Today's map has only 1 such district (most filled since), so it mainly protects future maps and new districts.
- Applies elsewhere?: revisit apartments (neighbour fill) once more than ~50 no-cell apartment deals exist.

### L-34: Riyal sign drawn upside down
- Date / phase: 2026-12-13, reported by the user on the live UI
- What happened: every Riyadh price showed the Saudi riyal sign upside down.
- Root cause: the SVG outline (from the OFL "Saudi Riyal Font") was already converted to SVG y-down coordinates, but `riyalIcon` still applied the font-style flip `matrix(1 0 0 -1 0 1268)`. Never rendered and compared with the official sign.
- Fix: flip removed (`frontend/shared/ui/format.js`); both versions rendered side by side and checked against the official sign.
- Guardrail: `test_L34_riyal_sign_is_not_flipped`.
- Advantage gained: the currency sign is correct in every result card.
- Applies elsewhere?: any glyph or icon imported from font outlines: render it once and look at it before shipping.

### L-35: A new warning broke the UI identity proof
- Date / phase: 2026-12-13, UI changes (report removal, credits)
- What happened: `identity_proof.py` reported 8 differing components. Its Riyadh fixture (Al-Wurud apartment) gained L-30's stale-district warning, so the Riyadh result card was 204 px taller than NYC's. L-30 and L-31 changed the result card and were deployed without running the UI checks from step 10 of CLAUDE.md.
- Fix: fixture moved to an Al-Sahafa apartment (current district data, no warning); 0 differing. The proof compares structure, so fixtures must carry no data-dependent paragraphs.
- Guardrail: `test_L35_identity_proof_fixtures_carry_no_warnings`.
- Applies elsewhere?: any API change that adds text to the result card: run `identity_proof.py` and `check_contrast.py` before deploy, not only pytest.

### L-36: Batch page scrolled sideways on phones
- Date / phase: 2026-12-13, full UI sweep (pages × en/ar × light/dark × 390/1440 px)
- What happened: at 390 px the batch page was 754 px wider than the screen (392 px at 768 px), in both languages. Every other page fit.
- Root cause: the required/optional column names were adjacent `<code>` chips with no whitespace, so the line had no break point; the page grid's `auto` column then grew to the widest line.
- Fix: a space between chips (`codes()` in `batch.js`) and `grid-template-columns: minmax(0, 1fr)` on `.bt-grid`; 0 px overflow at 390/768/1440, en and ar.
- Guardrail: `test_L36_batch_page_fits_a_phone`.
- Applies elsewhere?: the sweep (`scratchpad sweep.py`: console errors, failed requests, raw i18n keys, overflow, internal links) found nothing else. The internal styleguide page overflows 14 px at 390 px; it is not linked from the site.

### L-33: The Suhail scraper missed half of Riyadh
- Date / phase: 2026-12-13, found by cross-checking the free Xmap registry sample
- What happened: L-30 blamed the Real Estate Registry for 87 districts with no Suhail deals. Wrong: Xmap's registry sample had deals in 65 of them. The scraper scanned neighbourhood IDs 1003000–1004999 only; a probe found Riyadh city IDs from 1000115 to 1005440 (none below 1000000 or in 1012000–1030000). Half the city had been invisible since the Suhail switch.
- Root cause: the ID range was set from the districts found when the scraper was written, never checked against the training districts' coverage; L-30 accepted "not in the registry" without testing it against a second source.
- Fix: `ID_RANGE = range(1000000, 1012000)`; refresh re-fetched: history 57,145 → 118,154 deals, stale district × type cells 272 of 479 → 125 of 533. Point-in-time on the same 4,797 deals (old vs new serving medians): MedAPE 29.99 → 28.03%, newly visible districts 32.94 → 28.98%, districts seen before 27.58 → 27.57%, bias +7.2 → +4.7%; every 2026 quarter better; apartments 22.07 → 22.29%. Ranges refit: later-deal coverage 85.2%; benchmark coverage 80.7 → 78.7%, MedAPE 17.42 unchanged. Pins re-pinned with approval: Al-Wurud villa 6,842 → 7,680, Al-Hamra plot 3,913 → 4,914 (that cell rests on 4 deeds).
- Guardrail: `test_L33_suhail_scraper_covers_every_riyadh_neighbourhood_id` (retired 2026-12-18 with the Suhail scraper, L-41).
- Advantage gained: most of the city is priced from current deals again; L-30/L-31 warnings now fire far less.
- Applies elsewhere?: **the trainer is still blind to these districts**: it reads `features_riyadh_v2.csv` and a frozen Suhail snapshot (`data/new_data_2026-12-09/riyadh/suhail_riyadh_tx_combined_2025-06_2026-12.csv`, taken with the old ID range), neither touched by the refresh. Harness rerun 2026-12-13 reproduced every config to the decimal (leakfix,typedfill 15.42%). Done 2026-12-13 as trainer flags `fullholdout`/`fullscrape`: holdout 479 → 978 rows; retraining on the full scrape ties live v14 (14.73% both), so v14 stays; next baseline = `leakfix,typedfill,fullscrape`. Any coverage claim ("source X lacks Y") needs a second source before it is written down.

### L-37: NYC buildings split across address spellings
- Date / phase: 2026-12-13, NYC follow-up from L-27
- What happened: unit sales without a building ID (24% of 120,809) were grouped by borough, block and the raw street address, so "100 W 57TH STREET", "100 WEST 57TH STREET" and "100 WEST 57 STREET" were three buildings. 1,674 buildings were split this way (10,915 sales); each piece held part of the same-building evidence, and L-27 had to break ties between duplicate records at the same coordinates.
- Fix: `norm_address` in `build_nyc_unit_comps.py` (upper case; drop unit, punctuation and ordinals; short street words), used for the no-BIN key; 11,649 → 9,634 keys. The displayed address is unchanged.
- Out of time: all 2026 unit sales (history < 2026) MedAPE 21.25 → 21.13%; H2 2026 21.65 → 21.51%; sales without a BIN 24.34 → 24.24% / 23.81 → 23.29%; co-ops 25.0 → 24.9% / 24.2 → 23.6%; sales priced from ≥ 3 same-building sales 50.5 → 55.4% / 59.2 → 65.1%. Condos unchanged (most have a BIN). Ranges unchanged (H2 coverage 80.8%, ±62%). Monitor nyc_units 15.99 → 15.95%, rebaselined. Pins unchanged.
- Guardrail: `test_L37_unit_comps_merge_address_spellings`.
- Applies elsewhere?: any join on free-text addresses (Riyadh has none; NYC sales ↔ PLUTO use BBL).

### L-38: NYC co-op buildings split by year (no BIN after 2024)
- Date / phase: 2026-12-13, NYC co-op error diagnosis
- What happened: sales from 2025 on carry no building ID (BIN) — co-ops 0.1% vs 99.9% in 2022–24, condos ~68% vs ~99%. The unit-comps key is the BIN when present, else block + address, so every co-op building was two buildings: one with its 2022–24 sales, one with its 2025+ sales. On 2025 co-op sales (history < 2025) 0 of 11,016 found their own building; all were priced from neighbours. L-27's tie rule then picked one half at serving.
- Fix: `fill_bin` in `build_nyc_unit_comps.py` gives a no-BIN sale the BIN of earlier sales with the same block + normalised address, else the same lot (a co-op unit sale is on the building's lot). Building identity only, no prices: no look-ahead. 19,891 → 14,281 buildings.
- Measured: developed on 2025 (history < 2025): co-ops 25.09 → 22.49%, same-building evidence 0 → 82%. Confirmed once on 2026: all unit sales 21.13 → 20.30%, co-ops 24.93 → 23.15%, condos 18.26 → 18.12%; H2 2026 20.8% (co-ops 23.6 → 22.55). Ranges: H2 coverage 80.7%, median ±61.1% (was ±62.0). Monitor nyc_units 15.95 → 14.98%, coverage 85.3%, rebaselined. Pins unchanged.
- Lesson: when a source drops an ID column partway through, every key built on it silently splits by date. Check key coverage per year, not overall.
- Guardrail: `test_L38_unit_sales_without_bin_borrow_the_building_bin`.
- Applies elsewhere?: NYC building sales use BBL (present every year); Riyadh keys by district name (checked: 163/163 match).

### L-39: NYC condo buildings split by year (condo units have no BIN after 2024)
- Date / phase: 2026-12-13, follow-up of L-38
- What happened: after L-38, 27% of 2025+ condo sales still had no BIN (vs ≤ 1% in 2022–23). `fill_bin` recovers only 14% of them, because each condo unit is its own lot. So condo buildings stayed split between BIN-keyed (older) and address-keyed (newer) sales.
- Fix: condos with a DOF-roll `condo_number` are keyed by borough + condominium number (`C1|1234`) in every year; others keep BIN / address. 14,281 → 12,202 buildings.
- Measured: developed on 2025 (history < 2025): condos 19.21 → 18.70%, same-building evidence 62 → 69%. Confirmed once on 2026: all unit sales 20.30 → 20.04% (builder check 20.06, size slope refit 0.839 → 0.830), condos 18.14 → 17.74%; H2 2026 condos 19.34 → 18.52%. Co-ops unchanged. Ranges: H2 coverage 80.7%.
- Monitor caveat: the 150-case apartment benchmark went 14.98 → 15.75% (60 cases changed: 27 better, 33 worse). Those cases are Jul 2026+ sales, and the production table is built from all history, so each case's own sale is inside its building's median: the benchmark is a drift alarm, not a fair test of a comps-table change. The out-of-time H2 test covers the same period properly. Rebaselined.
- Guardrail: `test_L39_condo_units_keyed_by_condominium_number`.
- Applies elsewhere?: judge comps-table changes only on point-in-time splits (rule 1), never on the monitor benchmark.

### L-40: re-pin missed the cloud health routine
- Date / phase: 2026-12-13
- What happened: the Al-Wurud villa pin was re-pinned 6,842 → 7,680 in `tests/test_regression.py` (approved, after the L-33 scrape), but the daily cloud routine "THAMAN Space health check" (trig_01BWeVY2zBduBHj6WgxFQQS3) still required 6,073–7,423 (around 6,748). Its next run would have raised a false "THAMAN SPACE FAILURE". Caught 3 h before the run by listing the routine.
- Fix: routine check 2 now expects 7,680 ± 10% (6,912–8,448).
- Guardrail: the routine lives outside the repo, so no test can read it. Rule added to CLAUDE.md "Adding New Model Versions" step 8: any re-pin of the Al-Wurud villa or the Bed-Stuy A1 house must also update the routine (RemoteTrigger update), and the deploy check confirms both bands.
- Applies elsewhere?: any value copied outside the repo (routine prompts, README examples).

### L-41: A data source used without the owner's permission
- Date / phase: 2026-12-18, Riyadh v17 (branch riyadh-v17-nosuhail)
- What happened: from v6 on, Riyadh trained and served on Suhail deals (scraped from its API: training rows, the `log_suhail_n_trans` feature, the serving lag map, the size adjustment, the price ranges, the stale factors, the monitor cases, the transactions heatmap). Suhail's terms forbid using its data without written consent; none was ever given. Hiding the raw files (2026-12-18, v16) did not fix it: every fitted table still carried the data.
- Fix: v17 uses open data only (REGA indicators, MOJ open deeds, GASTAT, RCRC, OSM). Every Suhail-derived table was rebuilt from scratch, not merged (the lag map had kept "old" cells through `merged = dict(old)`), every parameter fitted on Suhail deals was refitted on MOJ deeds or dropped (per-type range levels L-24, stale factors L-30), and the scraper, its tests and the experiments built on Suhail files were removed. Buildings left the UI (no open data to train or check them).
- Measured (MedAPE, v16 → v17): Gate 2 PIT 8,147 MOJ deeds 25.77 → 25.48; Q2-2026 MOJ deeds 27.85 → 24.64; REGA 2025 villas 16.9 → 15.4; legal holdout (MOJ 2026 cells) 21.28 → 17.51.
- Lesson: a licence problem lives in every artefact fitted on the data, not only in the raw file. List the derived tables and parameters, not just the inputs.
- Guardrail: `test_riyadh_refresh_uses_open_data_only` and `test_moj_cells_in_serving_table_reproduce_the_trainer_rule` (tests/test_quarterly_refresh.py).
- Applies elsewhere?: any scraped source (listings were removed in v15/v16 for the same reason); record each source's licence in the README before using it.

### L-42: a fresh price index next to stale lags made Riyadh worse
- Date / phase: 2026-12-19, Riyadh v18 serving (research_notes/riyadh_repi_2026-12)
- What happened: Riyadh's open deed lags end 2026 Q2 (MOJ moved Riyadh to the Real Estate Registry), but GASTAT keeps publishing its price index. The obvious quarterly step is to extend the REI feature (`rei_clean`) to the newest GASTAT quarter. A point-in-time simulation on the 2,901 unseen 2026 MOJ deeds (3 seeds of the v18 recipe; lags 2–3 quarters behind) says that makes prices worse: 25.77 → 26.32% at 2 quarters, 26.94 → 27.90% at 3. The model never saw a fresh index beside old lags.
- Fix: keep `rei_clean` as trained. Move the served price by the GASTAT Riyadh-region index instead, from the lag map's quarter to the latest published quarter before today (`_riyadh_index_log`, table `data/processed/riyadh_index_rollforward.json` ← `scripts/serving_fits/build_riyadh_index_rollforward.py`, run by the quarterly refresh). Results: 25.77 → 25.67% at 2 quarters, 26.94 → 26.60% at 3, better on every seed. Bias at 3 quarters: +5.1% → +3.9%. National type series: no consistent gain.
- Limits: it recovers about 1/8 of the aging cost, and the index barely moved in the test window. On 2026-12-19 the factor is 0.9998 (2026 Q3 vs Q2).
- Guardrail: `test_L42_rei_not_newer_than_lags_and_index_rollforward_rule`.
- Applies elsewhere?: freshen inputs together, or test each one alone point in time. Jeddah's lags end 2026 Q3 too.

### L-43: Riyadh cross-validation leaked each district's own price
- Date / phase: 2026-12-21, review of the Riyadh v18 timeadj run (research_notes/riyadh_cvfix_2026-12)
- What happened: v18 reported OOF MedAPE 8.73% (R² 0.92) against a time holdout of 15.61%. The district features `district_encoded`, `district_type_encoded`, `district_apt_encoded`, `district_recent_encoded`, `district_apt_recent_encoded`, `district_median_price_sqm`, `district_median_price_apt_sqm`, `district_price_vs_city_avg` and `district_price_trend_slope` are target statistics computed once on the whole work set (scripts/data_riyadh/riyadh_feature_engineering.py). The CV is GroupKFold by district, so each validation district carried its own price mean (`district_encoded` correlates 0.95 with it). The OOF numbers in CLAUDE.md and the README (v13–v18) were optimistic.
- Fix: `EXP=cvfix` in training/train_riyadh_stack.py. The same fold models also predict their validation rows with training-fold stats (train-fold median / mean log1p price, as for a district absent from the work set). Report only: the Ridge meta-learner still learns from the usual OOF. Feeding it the honest OOF broke the holdout (31.8–39.6%), because the final models see real district stats. Model unchanged (holdout predictions identical on 3 seeds). Result `cv_honest` in the candidate meta.
- Measured (v18 recipe, 3 seeds): OOF MedAPE 8.75% → 17.63%, R² 0.92 → 0.60. This figure keeps the district's own earlier prices (its lags): a district whose history is known. With the history hidden too (EXP=cvfixlag, a district with no price history): v18 31.13%, R² 0.36; hybrid 30.56% / 0.38 (research_notes/riyadh_cvfix_2026-12/APT_CHECK.md). Known districts are measured by the time holdout and point-in-time deeds.
- Guardrail: `test_L43_riyadh_cv_reports_honest_oof` (the trainer keeps the cvfix code path; the README shows no leaky OOF); `test_L43_site_shows_deed_error_and_unseen_district_cv` (`/metrics` and `/riyadh/stats` serve the unseen-district CV from `riyadh_accuracy.json`, not the meta's 8.73%; a district without its own deed figure shows the single-deed MedAPE of its type (apartment 24.64%), not the 15.61% of district cells).
- Site (2026-12-21): the result card showed the cell holdout 15.61% as one property's typical error in every district outside `district_medape`, while single 2026 deeds score 23.09% (2,901 deeds); charts.html still hard-coded the v14 OOF 8.63% / R² 0.9243.
- Applies elsewhere?: any target statistic used as a feature under grouped CV must be computed inside the fold. NYC (frozen) uses NTA encodings the same way; not rechecked.

### L-44: Riyadh audit: index look-ahead in point-in-time scores, in-sample deed error, no-history CV saw the plot price
- Date / phase: 2026-12-21, read-only audit after the hybrid deploy, fixed locally on branch riyadh-audit-fixes
- What happened: (1) `score_riyadh_deals_pit.py` swapped the lag map per quarter but kept `serving_lags_asof_quarter` (2026 Q2) and today's date, so the GASTAT roll-forward moved every past deed by today's index (factor 0.99983 now; a later quarter's index would have leaked into the 2026 scores and every fit built on them). (2) The deed MedAPE (22.33%) and `district_medape` were measured on the same deeds the size adjustment was fitted on (in-sample). (3) `EXP=cvfixlag` (district with no price history) hid the lags but not the plots model's 7 `ta_*` columns, which are the district's own earlier plot price, so the hybrid's no-history CV (30.56%) still saw the district's history. (4) `/metrics` showed 117 features, not the plots model's 124.
- Fix: (1) inside the loop the lag quarter is the map's last quarter and "today" is the deed's quarter, so the index moves only to the latest quarter published before the deed (rescored: +0.017% on every deed). (2) `crossfit_pred` in fit_riyadh_size_adjustment.py: each quarter's deeds take the size fit of the other quarters; build_riyadh_accuracy.py and fit_riyadh_district_medape.py use it (in-sample kept as `in_sample_medape_pct`). (3) `ta_*` added to `_CV_LAG`; research_notes/retrain_2026-12/scripts/19_cvfixlag_ta_hybrid.sh + 20_cv_nohistory_hybrid.py. (4) `plots_n_features` in `/metrics`.
- Measured: single 2026 deeds, hybrid 22.33% in-sample → 22.78% cross-fit (apartments 24.54, plots 21.35); v18 23.09 → 23.76 (24.54 / 23.07). No-history CV, hybrid 30.56% → 31.20% (R² 0.36; plots 37.04 → 39.74) against v18 31.13% (plots 39.11): for a district with no history the hybrid's plots are slightly worse than v18's. The size refit on the rescored deeds put the apartment coefficients back at v18's, so served apartment prices equal v18's again.
- Guardrail: `test_L44_riyadh_pit_index_crossfit_and_nohistory_cv`.
- Applies elsewhere?: any error figure on data a serving adjustment was fitted on is in-sample; any "hide the history" CV must hide every feature built from the row's own earlier prices.


### L-45: the cleaners' price-outlier filter dropped test deeds by their own price
- Date / phase: 2026-12-22, read-only Jeddah audit (finding 1), fixed locally on branch outlier-filter-fix for both cities
- What happened: Jeddah's deed cleaner flags 1.5×IQR price outliers per district × year, and Riyadh's (`clean_moj_deeds.py`) per district × type in each batch, on sets that hold the test deeds; `fit_conformal_riyadh.market_deals` trimmed again per half-year (IAAO). Test deeds, point-in-time scores, the size adjustment, `district_medape` and the ranges were all measured on deeds that survived a filter using their own price. A real request is never trimmed, so the figures described the easy deeds only.
- Fix: training input stays filtered. Every test and serving fit uses all deeds, outliers flagged `iqr_out`. Riyadh: the cleaner writes its outliers to `data/processed/riyadh_moj_deeds_iqr_outliers.csv` (539 rows; `riyadh_moj_deeds.csv` byte-identical), `score_riyadh_deals_pit.py` scores them too, `market_deals` no longer trims by default, `riyadh_accuracy.json` reports both. Jeddah: `train_jeddah_stack.py check` scores a `served_all_deeds` style (the headline), reports a simple district-lag baseline on the same deeds, fits the ranges on all deeds and merges a range bucket under 100 residuals (`MIN_GROUP`; apartment|thin had 53) into its type; `meta` rewrites `jeddah_meta.json` without a refit.
- Measured: Jeddah 2026 Q2–Q3, 6 seeds: 14.04% on 7,101 clean deeds → 15.33% on all 7,594 (apartments 12.53 → 13.32, plots 16.76 → 19.06); baseline 16.14% (13.51 / 21.97); 2026 Q1 13.15 → 14.48. Ranges: Q3 coverage 81.6%, median ±34.7% (clean-deed fit 81.2% / ±29.5%). Riyadh hybrid, 2026 deeds cross-fit: 22.78% on 2,901 → 24.25% on 3,083 (182 outliers; apartments 24.54 → 25.85, plots 21.35 → 22.71; v18 23.76 → 25.28); clean deeds after the refit 22.56. Size refit on all deeds (Q2 raw 24.56 → 22.5). Ranges Q2 84.1% / ±55 → 84.6% / ±84: every Riyadh type now reads "low" confidence (apartment label width 1.44 vs cut-off 1.05). Holdout cells barely move: 14.94% with or without the outlier deeds in the cell medians (apartments 15.16 → 14.82, plots 14.75 → 14.94).
- Guardrail: `test_L45_outlier_filter_never_drops_test_deeds`.
- Applies elsewhere?: any filter on the target is a training choice only; a test or calibration set takes every row a user could send. NYC (frozen) drops bulk deeds by structure (≥ 3 units on one price), not by price; not rechecked.

### L-46: Riyadh ranges grouped by price tier read "low" everywhere once every deed counted
- Date / phase: 2026-12-22, after L-45, local branch outlier-filter-fix
- What happened: with every deed in the calibration (L-45) the type × predicted-price-tier ranges reached a median ±84% and 85.9% coverage on 2026 Q2 as served (target 80%); every Riyadh type read "low". The tiers split error for plots only (L-28), and the stale factor (1.30 / 1.50, fitted on tier groups) over-widened some groups and under-widened others (stale apartments in calm districts needed ≈ 3×).
- Fix: the group is type × the district's own price dispersion: IQR of log SAR/m² of that district's MOJ deeds of that type over the 4 quarters before the deed (point in time; outliers included), cut at the type's tertiles (d0 calm … d2 dispersed), fewer than 5 earlier deeds `nohist`. Deeds with a stale or missing district-type lag form their own calibrated `stale` group, with no factor on top (villas and buildings keep tier + factor: no typed deeds). Serving reads the latest 4 quarters (`district_dispersion` in `conformal_riyadh.json`, `_riyadh_disp_group`); the label reads the group width. Scoreboard and backtest use the same groups.
- Measured (calibrate 2026 Q1, test Q2, 1,111 deeds, as served): coverage 85.9% → 81.9% (apartments 86.0 → 80.3, plots 85.7 → 83.9), mean log width 1.354 → 1.219. Labels: before all "low" (MedAPE 23.9 / 21.0%); after 226 apartments and 312 plots "medium" (16.7 / 18.1%, coverage 77.9 / 83.7%), the rest "low" (34.6 / 32.9%). Production table: apartments d0 ±36%, d1 ±76%, d2 ±153%, stale ±134%; plots d0 ±68%, d1 ±54%, d2 ±93%, stale ±139%. Walk-forward monthly coverage 78.6–80.0%.
- Limits: the average gain is modest (−10% log width); half the deeds are narrower, the dispersed districts wider. Plot dispersion is not monotone in error (d0 > d1). Calibration deeds saw 2–3 earlier quarters (the deed file starts 2025 Q3), serving sees 4.
- Guardrail: `test_L46_riyadh_ranges_follow_district_dispersion_point_in_time`.
- Applies elsewhere?: a range conditioned on a price-free, point-in-time signal of local dispersion beats tiers of the prediction itself; Jeddah's fresh/thin buckets could use the same signal.

### L-47: /metrics kept the old Riyadh range groups and left Jeddah out
- Date / phase: 2026-12-23, read-only check of live vs local after the size-warnings deploy, fixed locally on branch docs-sync
- What happened: L-46 changed the served Riyadh ranges to type × district dispersion, but `_live_accuracy()` still preferred the `mondrian_type_tier_recency` row of `conformal_riyadh.json`, so `/metrics` and the analytics page showed 84.6% / ±84.2% while serving was 81.9% / ±87.2%. Jeddah (live since 2026-12-19) had no `/metrics` block, no live-accuracy row and no range line. `monitor_benchmark.json` was tracked but not COPYed, so the live page had no monitor baseline (local and live `/metrics` differed only there). Docs (README, thesis, technical report, demo script) had no Jeddah and stale test counts; charts.html fell back to 185,092 (all NYC sales) as the training count.
- Fix: `/metrics` reads `mondrian_type_dispersion_recency` for Riyadh, adds a `jeddah` block, a `jeddah_deeds` row (district-median baseline → model) and Jeddah ranges; charts.html shows them; Dockerfile COPYs `monitor_benchmark.json`; docs updated to the live numbers.
- Guardrail: `test_L47_metrics_report_the_ranges_and_cities_serving_uses`.
- Applies elsewhere?: every serving change must be followed to each page that reports it (`/metrics`, charts.html, README, thesis); a new city needs the same list.

### L-48: code review findings (Suhail path, PIT season, hard-coded year, Jeddah month, thesis references)
- Date / phase: 2026-12-23, read-only review of main f7f8565, fixed locally on branch review-fixes
- What happened: (1) `build_riyadh_market_tables.build_district_quarter` took every row of `riyadh_deals_2020_2026.csv` without a source filter; the tracked table is MOJ-only (the current `build_riyadh_deals.py` writes MOJ deeds only), but the 13 Dec local file still holds 51,218 Suhail rows, so running the function alone on it would have put Suhail back into `riyadh_district_quarter.csv` and the map layer. (2) `score_riyadh_deals_pit.py` sent no year or quarter, so every past deed was scored with today's quarter (`sale_quarter_sin/cos` are model inputs): the scores changed with the day the script ran. (3) `/predict/riyadh` capped the sale year at a literal 2025 instead of the model's last training year. (4) Jeddah requests took today's month while the district tables are those of the serving quarter; from 2027 the month would fall outside that quarter, which no training deed has. (5) The thesis cited two sources that could not be found (alotaibi2021, cbre2024 with a title that matches no CBRE report), an unsourced "45–60 days on market" claim, and the wrong Federal Register citation for the AVM rule (89 FR 64538, 7 Aug 2024, not 90 FR 3214). (6) `/batch` copied `/predict`'s NYC feature steps line by line.
- Fix: (1) MOJ rows only. (2) each deed sends its own year and quarter. (3) cap = the year before `holdout_cutoff_quarter_id` (20261 → 2025, unchanged today). (4) `serve_month`: today's month inside the serving quarter, else that quarter's nearest month (unchanged today: 2026-12 in 2026 Q4). (5) claims and references removed, AVM rule corrected. (6) shared `_nyc_feature_dict`.
- Measured: PIT season (2): 2026 deeds cross-fit 24.25% → 24.27% (apartments 25.85 → 25.76, plots 22.71 → 22.75; Q1 25.68 → 25.36, Q2 22.50 → 22.33). The tracked PIT file and the fits built on it are not rerun here; the next quarterly refresh picks the change up. Served prices of all three cities unchanged.
- Guardrail: `test_L48_review_fixes`.
- Applies elsewhere?: any script that replays the app on past rows must pass every date input the app would otherwise take from today; every cited source must be checked to exist before it goes into the thesis.

### L-49: security review findings (input bounds, error text, outside calls, limits, container, Actions)
- Date / phase: 2026-12-23, read-only security review, fixed locally on branch security-fixes (from review-fixes)
- What happened: (1) absurd or non-finite numbers reached the models: Riyadh area 1e308 and NYC area 1e308 gave a 500, NYC's 500 carried xgboost's internal path; a 100,000-character building class and 10¹² units were priced; "nan" in a unified form value gave a 500. (2) 500s and batch rows returned the raw exception text. (3) `/market/comps` took any point on Earth, called Nominatim for each new 100 m cell, kept both caches unbounded, and put Nominatim's postcode unescaped into a SoQL `$where`. (4) no request-size cap and no rate limit; the sitemap and `/api` built links from the client's Host header. (5) the container ran as root; GitHub Actions used moving tags; starlette 0.50.0 (10 advisories, incl. Host-header URL rebuild), pillow, pygments, anyio, certifi, fsspec, filelock had fixed versions available.
- Fix: (1) bounds and `allow_inf_nan=False` on every request model (NYC area ≤ 10M ft², floors ≤ 200, units ≤ 20,000, class ≤ 4 chars; Riyadh area ≤ 1 km²), unified form numbers must be finite, else 422. (2) generic 500 messages, details to the server log (`_public_error`). (3) `/market/comps` NYC bounds only, ZIP must match `^\d{5}(-\d{4})?$`, LRU caches of 4,096. `/nearby` radius ≤ 5 km. (4) `api/guards.py`: 1 MB body cap (413) and a per-client sliding-minute limit on POST and `/market/comps` (429), on in the Space only (`THAMAN_RATE_LIMIT=120`); links use `PUBLIC_BASE_URL` except on localhost. (5) Dockerfile `USER user` (uid 1000; caches in /tmp); Actions pinned to SHAs, `permissions: contents: read`; fastapi 0.128.1 → 0.168.4 (starlette 1.11.2) and the other upgrades in the lock. Not fixable yet: lightgbm 4.6.0 (no fixed version; only loads our own model files) and pillow 13.0.0 (one advisory with no fix).
- Measured: served prices of all three cities identical before and after; tests pass on the upgraded libraries.
- Guardrail: `test_L49_request_guards`.
- Applies elsewhere?: every number from a client is bounded and finite before a model sees it; every outside call a client can trigger is bounded by area, input shape and cache size.

### L-50: the rate limit counted every Space visitor under one key
- Date / phase: 2026-12-23, read-only live check after the L-49 deploy; fixed locally on branch rate-limit-per-visitor
- What happened: L-49 keyed the per-minute limit on the last X-Forwarded-For hop. Behind the Space proxy that hop is not the visitor: while one address sent a burst, a request from a different address (a separate fetcher) got 429, and the same request got 422 a minute later. One heavy user could block everyone. Hugging Face does not document its proxy chain (docs searched; Gradio reads only the forwarded host and protocol).
- Fix: `api/guards.py` `client_ip`: walk the hops from the right, skip non-public addresses (private, loopback, link-local, CGNAT, reserved) and THAMAN_TRUSTED_PROXIES CIDRs, take the first public one; no forwarded header → the socket peer if public. No public hop or a malformed hop → unknown → not limited (counted in `RateLimit.unknown`). The first limited request logs the chain's shape without addresses (`header_shape`), so the Space log shows where the visitor sits. If that log reads two public hops, set THAMAN_TRUSTED_PROXIES to the proxy's range.
- Guardrail: `test_L50_rate_limit_per_visitor`.
- Applies elsewhere?: a per-client control behind someone else's proxy must find the client from the right with the proxies it trusts named, and must fail open (no limit) rather than shared (one limit for everyone).

### L-51: a raw NaN in the JSON body gave a 500, not the 422 that L-49 promised
- Date / phase: 2026-12-23, found while writing the API guide (docs/API.md), fixed locally on branch nan-422
- What happened: L-49's check sent "nan" as a string inside the unified form values. A bare `NaN` literal in the body (Python's json accepts it) reaches pydantic as a float; the model refuses it (bounds / `allow_inf_nan=False`), but FastAPI's default 422 handler echoes the refused input and Starlette's JSON encoder refuses NaN, so the reply became a plain 500. Live Space, 2026-12-23: `/predict/riyadh` (area NaN), `/predict` (latitude NaN) and `/api/riyadh/predict` (latitude NaN) all answered 500. No model ever saw the value; nothing leaked beyond "Internal Server Error".
- Fix: own `RequestValidationError` handler in api/main.py: same 422 body as FastAPI's, with non-finite floats written as text ("nan", "inf").
- Measured: the three requests answer 422; served prices of all three cities identical.
- Guardrail: `test_L51_raw_nan_body_is_422`.
- Applies elsewhere?: a check of "refuses bad input" must send the bad value the way a client can (raw JSON literal), not only the way the UI does.

### L-52: the home page showed Jeddah's R² as 0 and NYC's training-holdout error without saying so
- Date / phase: 2026-12-26, found while preparing LinkedIn screenshots; fixed locally on branch site-text-fixes
- What happened: the landing page's city cards printed `model.r2`, `model.medape` and features for every city. Jeddah has no holdout R² (`r2: null`), and `Intl.NumberFormat` prints null as "0". NYC's card read 20.32% (the 2025 training holdout) while the CV and LinkedIn quote 15.6% (3,631 newer sales through the API, `/metrics`): both true, neither labelled. The page also said "New York City or Riyadh" and "Two cities".
- Fix: `api/city_meta.py` `_tiles` gives each card its figures with what they were measured on (NYC test sales + newer sales; Riyadh district prices + single deeds; Jeddah 2026 deeds + district-median baseline), R² only where it exists, else the feature count; `frontend/landing.html` renders them with `landing.tile.*` labels; lead and title name all three cities.
- Measured: prices unchanged in all three cities; no label clipped at 320 px in Arabic or English.
- Guardrail: `test_L52_landing_tiles_labelled`.
- Applies elsewhere?: never print a metric without what it was measured on, and never format a missing number (it reads 0).

