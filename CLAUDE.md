# THAMAN — Developer Guide for Claude

## Project
AI-powered property valuation (AVM) for NYC + Riyadh.
BSc graduation project — Umm Al-Qura University, 2026.

## Quick Start
```bash
cd /Users/totam/Desktop/THAMAN/new_try
uvicorn api.main:app --port 8000          # start API
python -m pytest tests/ -v               # run all 117 tests
open http://localhost:8000/ui             # open UI (ES modules need the server)
```

## Architecture

```
api/main.py          FastAPI v2 — /predict (NYC), /predict/riyadh, /nearby, /batch, /health
models/scorer.py     ThamanScorer — loads NYC stack (v22, 134 features) + Riyadh stack (v12, 149 features)
api/spatial.py       SpatialLookup — NTA, subway, parks, waterfront, commuter rail, income, etc.
api/unified.py       GET /api/{city}/meta, /api/{city}/outline, POST /api/{city}/predict (v2 UI)
api/city_meta.py     per-city config served by /meta (types, fields, overlays, batch field maps)
frontend/            v2 unified UI — index.html → app/main.js; shared/ui/*.js components,
                     shared/tokens.css, shared/i18n/{en,ar}.json, shared/cities.js, shared/features.js
frontend/charts.html Analytics dashboard — model versions, borough breakdown, feature importance
training/            train_stack_v12.py (NYC), train_stack_riyadh_v2.py (Riyadh)
tests/               117 tests across 11 files — api, scorer, feature parity, shap, regression, golden, distribution, load
```

## Models

### NYC Stack v22
- R² = 0.6495, MedAPE = 20.32%, 134 features
- Stack: XGB-A + XGB-B + LGB + CatBoost + Ridge meta
- Key features: NTA encoding, subway proximity, school scores, park distance, waterfront, BBL history, income, flood zone, landmarks, NTA×bldgtype temporal lags
- Spatial 10-fold GroupKFold CV by NTA

### Riyadh Stack v12
- Holdout R² = 0.8014, MedAPE = 15.59%, 149 features
- OOF R² = 0.9348, MedAPE = 8.25%
- Stack: XGB-A + XGB-B + LGB + CatBoost + Ridge meta
- Key features: district encoding, type-stratified temporal lags, metro proximity, hub distances, Haraj asking prices, Suhail transaction density
- 5-fold GroupKFold CV by district

## Key Files
| File | Purpose |
|---|---|
| `models/thaman_stack.pkl` | NYC v22 trained stack (134 features) |
| `models/riyadh_stack.pkl` | Riyadh v12 trained stack (149 features) |
| `models/meta.json` | NYC feature names, NTA encodings, BBL lookup, income lookup |
| `models/riyadh_meta.json` | Riyadh feature names, district encodings, metro lookup, Haraj lookup |
| `api/main.py` | FastAPI endpoints — feature engineering at inference time |
| `models/scorer.py` | ThamanScorer.predict(), explain(), adaptive_confidence() |
| `api/spatial.py` | SpatialLookup — all geospatial feature enrichment (NYC) |

## Adding New Model Versions

1. Update `training/train_stack_v12.py` — add feature computation block, update version string, update `meta.update({})` with new lookup maps.
2. Run training: `python training/train_stack_v12.py` (~70 min).
3. Update `models/scorer.py` — add new version string to BOTH version lists in `__init__` and `_predict_raw`.
4. Update `api/main.py` — add feature injection block for new features.
5. Model name/metrics reach the UI via the API response (`model`, `medape`) — no frontend edit. New model features need a label entry in `frontend/shared/features.js` (contract test enforces it).
6. (removed — `app.js` deleted in v2 UI)
7. Update `frontend/charts.html` — NYC_VERSIONS array, baseline chart, stack compare chart.
8. Update `tests/test_regression.py` — re-pin expected_price values.
9. Update `tests/test_scorer.py` and `tests/test_feature_parity.py` — feature count assertions.
10. Run `pytest tests/ -v` — confirm 117/117. UI checks: `python scripts/identity_proof.py` (API on :8000) must print 0 differing; `python scripts/check_contrast.py` 0 failures.

## Data files on the HF Space
The Space image only has what the `Dockerfile` COPYs (small, git-tracked files) plus what
`download_models.py` `FILES` pulls from the `Turki-Almurahhem/thaman-models` hub repo.
A new data file the API reads must go in one of those two places, or the live Space
silently degrades. Map-layer stats are precomputed:
- `data/processed/nta_layer_stats.json` ← `python scripts/build_nta_layer_stats.py`
- `data/raw/suhail_riyadh_quarterly.csv` ← `python scripts/aggregate_suhail_quarterly.py`

## Inference Pipeline (NYC)

```
POST /predict → feature_vector() → SpatialLookup enrichment → ThamanScorer.predict()
                                 → NTA lookup → subway/park/income → SHAP explain
                                 → adaptive_confidence() → AVM QC → response JSON
```

## i18n
- All UI strings in `frontend/shared/i18n/{en,ar}.json` (key parity tested); `shared/ui/i18n.js` `t()`.
- `setLang()` in `app/main.js` re-renders; RTL via `dir` + logical CSS properties.
- Decisions/deviations from the UI spec: `DECISIONS.md`; migration summary: `CHANGELOG.md`.

## Tests
```
tests/test_api.py           22 tests — endpoints, validation, QC block, luxury flag
tests/test_scorer.py        17 tests — feature names, predict, SHAP, confidence
tests/test_feature_parity.py 15 tests — feature counts, NTA lookup, v11/v12/v22 features
tests/test_shap.py          14 tests — SHAP drivers structure, sensitivity, Riyadh
tests/test_regression.py     6 tests — pinned output regression (±5%)
tests/test_golden.py         9 tests — known price ranges (broad ±40%)
tests/test_distribution.py  12 tests — grid median, borough ordering, Riyadh range
tests/test_load.py           5 tests — concurrent load (10 threads)
```

## Data Sources
- NYC: Citywide Rolling Calendar Sales, PLUTO, ACS Census (income), NYC Open Data (311/NYPD/Parks/Schools), Overture Maps POIs, LIRR/Metro-North stations, MTA subway, Citi Bike, NYC coastline
- Riyadh: Suhail transaction data (33,837 tx May 2025–May 2026), Haraj listings (May 2026, 1,824 listings), OSM POIs, Riyadh Metro (94 stations), REI indices
