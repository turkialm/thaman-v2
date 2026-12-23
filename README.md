---
title: THAMAN Property Valuation
emoji: 🏙️
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
license: mit
---

# 🏙️🕌 THAMAN — AI Property Valuation for New York, Riyadh and Jeddah

> Interactive AVM for **New York City**, **Riyadh** and **Jeddah** using stacked ensemble ML, SHAP explainability, and geospatial enrichment.

**Live demo:** https://huggingface.co/spaces/Turki-Almurahhem/thaman  
**GitHub:** https://github.com/turkialm/thaman-v2

---

## What It Does

| City | Flow |
|---|---|
| 🗽 **NYC** | Click map → fill building details → USD estimate + confidence interval + SHAP drivers + 19-factor spatial grid |
| 🕌 **Riyadh** | Click map → select property type + area → SAR/m² estimate + calibrated price range + SHAP drivers + asking-price check + district trend |
| 🌊 **Jeddah** | Click map → apartment or residential plot + area → SAR estimate + calibrated price range + SHAP drivers |

- Switch city with the city selector (NYC / Riyadh / Jeddah)
- Co-op/condo apartments (NYC) priced from same-building comparable sales
- Warnings when a district has no recent sales of the chosen type (wider range), and for sizes the open deeds barely cover: apartments under 40 m², plots of 2,000 m² or more in Riyadh and 5,000 m² or more in Jeddah (price unchanged, read as low confidence)
- Full bilingual EN/AR with RTL support
- Share any estimate via URL — restores form + auto-runs on open
- Install as PWA on mobile (iOS + Android)
- Batch valuations via CSV upload (up to 50 properties)
- Embeddable iframe widget

---

## Screenshots

<!-- Absolute GitHub LFS links: the Hugging Face Space does not store these PNGs, so relative paths show broken there. -->

| NYC — map and property form | Riyadh — villa estimate, Arabic interface |
|---|---|
| ![NYC map](https://media.githubusercontent.com/media/turkialm/thaman-v2/main/docs/screenshots/nyc_map.png) | ![Riyadh villa estimate in Arabic](https://media.githubusercontent.com/media/turkialm/thaman-v2/main/docs/screenshots/riyadh_villa_ar.png) |
| **Riyadh — residential plot, English interface** | |
| ![Riyadh plot estimate in English](https://media.githubusercontent.com/media/turkialm/thaman-v2/main/docs/screenshots/riyadh_plot_en.png) | |

Captured from the live Space while it served Riyadh Stack v16 (NYC on 2026-12-16; Riyadh on 2026-12-18), so the Riyadh prices shown are v16's: villa Al-Wurud 300 m² SAR 2,399,400, plot Al-Hamra 600 m² SAR 3,103,800. The hybrid (2026-12-21) prices the same villa at SAR 2,721,900. The villa's typical error reads "not measured" because the 2026 test deeds had no villas, and the card says why.

## Pages

| URL | Description |
|---|---|
| `/` | Landing page |
| `/ui` | Interactive map app |
| `/ui/charts.html` | Analytics dashboard — live accuracy, model history, borough/district breakdown |
| `/ui/batch.html` | Batch CSV valuation — NYC or Riyadh, download results |
| `/ui/embed.html` | Lightweight embeddable widget |
| `/docs` | Swagger API docs |

---

## Model Performance

### NYC — Stack v22 (134 features · 185K sales 2022–2026, trained on the oldest 157K)

> **Frozen since 2026-12-16.** NYC stays live as served (model, apartment comparables, calibration fitted on sales to 2026-10-31) but is no longer retrained or refreshed; development focuses on Saudi cities.

| Metric | Value |
|---|---|
| R² holdout | 0.6495 |
| MedAPE | 20.32% |
| CV | 10-fold Spatial GroupKFold by NTA |
| Stack | XGB-A + XGB-B + LightGBM + CatBoost + Ridge meta |

Borough MedAPE (training holdout): Manhattan 35.2% · Bronx 21.1% · Brooklyn 20.6% · Queens 17.4% · Staten Island 14.4%

Live, out of time (sales the model never saw, through the real API, after market calibration): **15.6% MedAPE** on 3,631 whole-building sales from H2 2026. Co-op/condo apartments are priced from same-building comparables: **20.1% MedAPE** on 21,082 apartment sales from 2026.

Key features: NTA × building-type temporal lag (2 lags + momentum), BBL building-level LOO $/sqft history, 57K Overture POIs (12 categories).

### Riyadh — Stack v18 hybrid (117 features, plots model 124 · open data only · 2018–2026)

| Metric | Value |
|---|---|
| Cross-validation by district, earlier prices known (5-fold GroupKFold, in-fold district stats) | R² 0.61 · MedAPE 17.4% |
| Cross-validation, district with no price history of its own | R² 0.36 · MedAPE 31.2% |
| Holdout R² (MOJ 2026 Q1–Q2 district cells, unseen) | 0.79 |
| Holdout MedAPE (per district cell) | 14.9% |
| Individual MOJ deeds, 2026 Q1–Q2 (per property, point in time, as served, price outliers kept) | 24.3% |
| CV | 5-fold Spatial GroupKFold by district |
| Stack | XGBoost + LightGBM + CatBoost + Ridge meta |

The served model is a hybrid: residential plots are priced by a second stack that adds a time-adjusted district plot price (7 features from earlier quarters only); apartments and villas by v18. Holdout MedAPE by type (cells / single deeds): Apartment 15.2% / 25.9% · Residential Plot 14.8% / 22.7% (v18 alone: plots 16.4% / 24.6%, all deeds 25.3%). MOJ deeds carry no villa or building type. Trained on 7,303 district × type × quarter records through 2025, tested on 215 from 2026. A cell is a median of at least 3 deeds, so its error is lower than one property's. The deed error uses a size adjustment fitted on the other quarter's deeds (L-44) and counts every deed, including the 182 the training cleaner's price-outlier filter drops (22.6% without them, L-45). For a district with no price history the plots model gives no gain (plots 39.7% vs v18 39.1%).

v18 (2026-12-18) serves the price index and the district × type encoding exactly as the model was trained on them (point-in-time GASTAT index; one encoding per district and type instead of an all-type median). Open data only (since v17): REGA sales indicators, MOJ sale deeds (open.data.gov.sa) and GASTAT indices; no Suhail deals (its terms forbid use without written consent) and no listing data. Price ranges, the size adjustment and the per-district error are fitted on MOJ deeds of 2026. MOJ open deeds end in 2026 Q2 (deeds moved to the Real Estate Registry), so district prices and the plots model's time-adjusted price are frozen there. Villa prices are checked against REGA 2025 villa indicators (90 districts, 15.6% median gap). Buildings are no longer offered in the UI (13 training rows, nothing open to measure them).

How precise are these figures? Deeds of one district share their errors, so intervals resample districts inside each quarter (2,000 draws): single deeds 24.35% [21.6, 27.5] (3-seed mean; the served seed reads 24.25%), holdout cells 14.68% [12.1, 18.0]. By district price level, apartments in the cheapest third of districts are the weakest group (37.0%) and those in the most expensive third the best (17.7%); plots run the other way (17.7% cheap, 27.4% expensive). Script: `research_notes/bootstrap_ci_2026-12/bootstrap.py`.

Key features: type-stratified district lag prices, Riyadh Metro proximity (94 stations), REI indices, district amenities and rents.

### Jeddah — Stack v1, L1 loss (15 features · single MOJ deeds · 2021–2026 Q3)

| Metric | Value |
|---|---|
| Single deeds 2026 Q2–Q3 (7,594, point in time, as served, every deed, mean of 6 seeds) | MedAPE 15.09% [14.2, 16.4] |
| Apartments / plots | 13.47% / 18.11% |
| Baseline: district × type median of the last 4 quarters | 16.14% (apartments 13.51%, plots 21.97%) |
| Single deeds 2026 Q1 (3,894) | 13.97% (baseline 15.81%) |
| Cross-validation by district (earlier prices known) | 14.76% |
| 80% price ranges, fitted on 2026 Q2, tested on Q3 | coverage 81.0%, median ±34.7% |
| Stack | LightGBM + XGBoost + CatBoost (L1 loss) + Ridge meta |

Jeddah is trained on 89,823 single deeds (Riyadh's recipe needs typed district series that Jeddah lacks); deeds without a type are labelled apartment or plot by a classifier. The model beats the baseline by 1.05 points overall (paired interval 0.33–1.90) and by 3.9 points on plots; on apartments the district median is already as good (−0.04, interval −0.44 to +0.30). Not adopted after testing on the same splits and seeds: a residual target against the district median (15.19–15.37%), a monotone-in-area model (15.72%), dropping repeated deeds (15.81%).

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML | XGBoost, LightGBM, CatBoost, scikit-learn Ridge |
| Backend | FastAPI + Uvicorn |
| Spatial | SciPy BallTree/cKDTree, GeoPandas, Polars |
| Explainability | SHAP TreeExplainer — bar + waterfall views |
| Frontend | Leaflet.js, Chart.js, vanilla JS (bilingual EN/AR) |
| Mobile | PWA (manifest + service worker), CSS bottom-drawer |
| Deployment | Docker (Hugging Face Spaces) |

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model load status + data-integrity check |
| `POST` | `/predict` | NYC single estimate (USD) |
| `POST` | `/predict/riyadh` | Riyadh single estimate (SAR/m²) |
| `POST` | `/batch` | NYC batch — up to 50 properties |
| `POST` | `/batch/riyadh` | Riyadh batch — up to 50 properties |
| `GET` | `/riyadh/stats` | Riyadh analytics |
| `GET` | `/metrics` | Live model metrics |
| `GET` | `/scatter?city=nyc\|riyadh` | Predicted-vs-actual scatter data |
| `GET` | `/api/{city}/meta` | City config for the UI (types, fields, overlays) |
| `POST` | `/api/{city}/predict` | Unified estimate used by the UI (`nyc`, `riyadh` or `jeddah`) |
| `POST` | `/batch/jeddah` | Jeddah batch |
| `GET` | `/layers/jeddah-district` | Jeddah district layer |
| `GET` | `/riyadh/district-trend` | District price trend (SAR/m² by quarter) |
| `GET` | `/riyadh/market-index` | Riyadh market index (GASTAT REPI) |
| `GET` | `/layers/nta` | NYC NTA choropleth GeoJSON |
| `GET` | `/layers/nyc-heatmap` | NTA-level sales heatmap |
| `GET` | `/robots.txt` | SEO |
| `GET` | `/sitemap.xml` | Dynamic sitemap |

### NYC Example
```bash
curl -X POST https://turki-almurahhem-thaman.hf.space/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude":40.6892,"longitude":-73.9442,"gross_square_feet":1800,
       "building_age":55,"bldgclass":"A1","borough":3,"numfloors":2,"residential_units":1}'
```

### Riyadh Example
```bash
curl -X POST https://turki-almurahhem-thaman.hf.space/predict/riyadh \
  -H "Content-Type: application/json" \
  -d '{"latitude":24.7136,"longitude":46.6753,"property_type":"شقة","area_sqm":150}'
```

### Embed Widget
```html
<iframe src="https://turki-almurahhem-thaman.hf.space/ui/embed.html"
        width="340" height="560" frameborder="0"></iframe>
```

---

## Run Locally

```bash
git clone https://github.com/turkialm/thaman-v2.git
cd thaman-v2
pip install -r requirements.txt
uvicorn api.main:app --port 8000
# Open: http://localhost:8000
```

First startup ~30 sec — loads both ML stacks + spatial data.

---

## Project Structure

```
├── api/
│   ├── main.py           # FastAPI endpoints + feature engineering at inference
│   ├── unified.py        # /api/{city}/meta, /outline, /predict (UI v2)
│   ├── city_meta.py      # Per-city UI config
│   ├── models.py         # Pydantic schemas
│   ├── riyadh_market.py  # Riyadh district trends + market index
│   └── spatial.py        # NYC spatial lookups (NTA, transit, parks, income ...)
├── models/
│   ├── scorer.py         # ThamanScorer — stacked ensemble inference
│   ├── stack_shap.py     # Exact stack SHAP
│   ├── conformal.py      # Calibrated price ranges
│   ├── jeddah.py         # Jeddah Stack v1 serving (features, ranges, SHAP)
│   └── *.pkl / *.json    # NYC v22, Riyadh v18 hybrid and Jeddah v1 stacks, pulled from the HF model repo at build
├── frontend/
│   ├── landing.html      # Landing page
│   ├── index.html        # Dual-city map app → app/main.js (ES modules)
│   ├── app/              # App modules (form, results, map, layers, batch, report)
│   ├── shared/           # UI components, tokens.css, i18n/{en,ar}.json
│   ├── charts.html       # Analytics dashboard
│   ├── batch.html        # Batch CSV valuation
│   ├── embed.html        # Embeddable iframe widget
│   ├── manifest.json     # PWA manifest
│   └── sw.js             # Service worker
├── training/
│   ├── train_nyc_stack.py        # NYC stack
│   ├── train_riyadh_stack.py     # Riyadh stack (v18 hybrid: EXP=leakfix,typedfill,mojext,reifix,typedtmpl [+timeadj,timeadjplots for plots])
│   ├── train_jeddah_stack.py     # Jeddah stack (check = 6 seeds on 2026 splits; fit = served model)
│   └── archive/                  # Earlier Riyadh recipes (v12, v13)
├── scripts/
│   ├── data_nyc/ data_riyadh/    # Fetch + build data (MOJ deed cleaner, PLUTO, condo fix ...)
│   ├── serving_fits/             # Calibration, ranges, apartment comparables, Riyadh lags
│   ├── refresh/                  # Quarterly refresh, no retrain (Riyadh; NYC frozen)
│   ├── monitoring/               # Weekly accuracy monitor, scoreboard, backtest, drift
│   ├── experiments/              # 3-seed experiment harness
│   └── ui_checks/                # Identity proof + contrast checks
├── data/
│   ├── processed/        # Serving tables (calibration, ranges, comps, lags, market JSON)
│   └── raw/              # Source data (large files live in the HF model repo)
├── docs/                 # API.md (public API guide), LEARNING_LEDGER.md (mistakes + guards), EXPERIMENTS.csv, data notes
├── tests/                # 244 tests across 20 files
├── Dockerfile
└── requirements.txt
```

---

## Data Sources

### NYC
- **Property Sales** (185K; 157K for training) — NYC Open Data Rolling Calendar 2022–2026
- **Building Data** — NYC DCP PLUTO 25v4 / 26v3; DOF condo unit roll (unit floor areas)
- **Transit** — MTA subway, bus stops, LIRR/Metro-North
- **POIs** — Overture Maps (57K POIs, 12 categories)
- **Census** — ACS 5-Year income (2,327 tracts)
- **Other** — NYPD crime, HPD violations, DOB permits, flood zones, historic districts

### Riyadh
- **Transactions** — REGA sales indicators by district × type ([rega.gov.sa open data](https://rega.gov.sa)) and Ministry of Justice sale deeds ([open.data.gov.sa](https://open.data.gov.sa), Saudi Open Data License; Riyadh city to 2026 Q2, after which deeds moved to the Real Estate Registry)
- **Metro, bus, air quality, commercial services, entertainment** — [Royal Commission for Riyadh City (RCRC) open data portal](https://opendata.rcrc.gov.sa), Saudi Open Data License (Riyadh Metro: 94 stations, 6 lines; 3,010 bus stops; 17 air-quality stations)
- **POIs** — OSM (mosques, malls, schools, hospitals, parks)
- **Price Index** — REGA REI (by type) and GASTAT Real Estate Price Index

### Jeddah
- **Transactions** — Ministry of Justice residential sale deeds 2021–2026 Q3 ([open.data.gov.sa](https://open.data.gov.sa), Saudi Open Data License)
- **Type prior** — REGA sales indicators (apartment share by quarter)
- **Districts** — OpenStreetMap polygons (ODbL)

---

## Tests

```bash
python -m pytest tests/ -q   # 244 tests across 20 files
```

Covers endpoints and validation, scorer and SHAP, train/serve feature parity, pinned regression prices (±5%), calibrated ranges, the accuracy monitor, the quarterly refresh, the UI contract, the Dockerfile, and one guard test per entry in `docs/LEARNING_LEDGER.md`.

---

## License

Code: [MIT](LICENSE). Data files keep their sources' terms (NYC Open Data, MOJ, REGA, GASTAT and RCRC open data under the Saudi Open Data License, OpenStreetMap, Overture Maps); the MIT license does not cover them.

---

## Author

Created by **Turki Almurahhem** · [turkialmurahhem@gmail.com](mailto:turkialmurahhem@gmail.com) · [LinkedIn](https://www.linkedin.com/in/turki-almurahhem)

Originally a BSc graduation project (Umm Al-Qura University, 2026).
