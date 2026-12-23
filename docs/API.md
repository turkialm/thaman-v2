# THAMAN public API

THAMAN prices residential property in Riyadh, Jeddah and New York City. The API is the one the web app uses, so the
numbers it returns are the numbers a visitor sees.

- Base URL: `https://turki-almurahhem-thaman.hf.space`
- Interactive schema (every field, try it in the browser): `/docs` (Swagger) and `/openapi.json`
- No key, no sign-in. JSON in, JSON out (`Content-Type: application/json`).
- Prices are estimates from open data, for information only; they are not an appraisal.

Every example below was produced by the current code (2026-12-23) and trimmed with `…`. Your figures will differ as the
data and the date move on.

## Which endpoint to use

| You want | Endpoint |
|---|---|
| One price, any city, one request shape | `POST /api/{city}/predict` (`city` = `riyadh`, `jeddah`, `nyc`) |
| The form for a city (property types, fields, limits) | `GET /api/{city}/meta` |
| Riyadh with the full Riyadh-specific answer | `POST /predict/riyadh` |
| New York City with the full NYC answer (QC block, spatial features) | `POST /predict` |
| Up to 50 properties at once | `POST /batch/riyadh`, `POST /batch/jeddah`, `POST /batch` (NYC) |
| Recorded NYC sales near a point | `GET /nearby` |
| Recent NYC sales in the nearest ZIP code (NYC DOF records) | `GET /market/comps` |
| Is the service up, how fresh is its data | `GET /health` |
| Accuracy figures the app shows | `GET /metrics` |

## Coverage

| City | Property types | Area | Currency |
|---|---|---|---|
| Riyadh | `apartment`, `villa`, `residential_plot` (`/predict/riyadh` also takes the Arabic names شقة, فيلا, قطعة أرض-سكنى, and `building`) | m², 20–20,000 in the form | SAR |
| Jeddah | `apartment`, `residential_plot` | m², 40–20,000 in the form | SAR |
| New York City | NYC building class codes; the form offers `A1 A5 B2 C0 C1 R1 D4 C6 S1` | ft² (gross), 100–500,000 in the form | USD |

A point outside a city's coverage is refused with 422 (for example `"Location is outside Jeddah coverage"`).

## `GET /api/{city}/meta`

The form definition the web app draws: `property_types`, `fields` (id, unit, min, max, required), `regions` (NYC
boroughs), `examples`, `batch` field maps, currency and area unit, and the model's accuracy figures. Read it once
and build your request from it.

```json
{
  "currency": "SAR", "area_unit": "m2",
  "property_types": [{"id": "apartment", …}, {"id": "villa", …}, {"id": "residential_plot", …}],
  "fields": [{"id": "area", "kind": "number", "unit": "area", "min": 20, "max": 20000, "required": true}],
  "regions": [], …
}
```

An unknown city answers 404.

## `POST /api/{city}/predict`

One request shape for all three cities.

| Field | Type | Notes |
|---|---|---|
| `latitude`, `longitude` | number | required, finite |
| `property_type` | string | an id from `/meta` `property_types` |
| `values` | object | field id → value; `area` is required (m² for Riyadh/Jeddah, ft² for NYC) |
| `region` | string | NYC borough code `"1"`–`"5"` (1 Manhattan, 2 Bronx, 3 Brooklyn, 4 Queens, 5 Staten Island) |

Query: `explain=false` returns the price first. Riyadh still returns its drivers; Jeddah skips them; NYC starts the
explanation in the background, so ask again with `explain=true` (the default) to get it.

Riyadh:

```bash
curl -s -X POST "$BASE/api/riyadh/predict?explain=false" -H 'Content-Type: application/json' \
  -d '{"latitude": 24.7136, "longitude": 46.6753, "property_type": "apartment", "values": {"area": 150}}'
```

```json
{
  "city": "riyadh", "currency": "SAR", "area_unit": "m2",
  "prediction": 1308600, "low": 560098, "high": 3057378, "interval_level": 0.8,
  "price_per_unit": 8724, "area": 150.0, "region": "الورود",
  "model": "riyadh_v18_hybrid_plots", "medape": 25.85, "label_width": 1.9084,
  "warnings": ["RIYADH_STALE_DISTRICT"], "warning_vars": {"q": "2023 Q3"}, "notes": [],
  "base_value": 455800.0,
  "shap": [{"feature": "district_type_encoded", "value": 8.6624, "contribution": 0.3414}, …],
  "explained": true,
  "nearby": [{"feature": "dist_metro_m", "value": 876.7}, …],
  "extras": {}
}
```

Jeddah:

```bash
curl -s -X POST "$BASE/api/jeddah/predict?explain=false" -H 'Content-Type: application/json' \
  -d '{"latitude": 21.58, "longitude": 39.17, "property_type": "apartment", "values": {"area": 180}}'
```

```json
{
  "city": "jeddah", "currency": "SAR", "area_unit": "m2",
  "prediction": 717690, "low": 525786, "high": 941187, "interval_level": 0.8,
  "price_per_unit": 3987, "area": 180.0, "region": "الفيصلية",
  "model": "Jeddah Stack v1", "medape": 13.47, "label_width": 0.5788,
  "warnings": [], "notes": [], "shap": [], "explained": false,
  "nearby": [{"feature": "dist_balad_m", "value": 9024}], …
}
```

New York City (a Brooklyn A1 house of 2,000 ft²):

```bash
curl -s -X POST "$BASE/api/nyc/predict?explain=false" -H 'Content-Type: application/json' \
  -d '{"latitude": 40.6872, "longitude": -73.9418, "property_type": "A1", "region": "3", "values": {"area": 2000}}'
```

The answer has the same keys as above, in USD (`prediction` 1,811,851, range 1,154,779–2,842,799). Blank NYC fields
(age, floors, units) get validated defaults, so the figure differs a little from the `/predict` example below, which
states an age of 100 years.

Reading the answer:

- `prediction` is the estimated total price; `low`–`high` is an 80% range (on unseen sales about 8 in 10 actual
  prices fall inside it).
- `medape` is the typical error (median absolute percentage error) for this type, in percent.
- `label_width` drives the app's confidence label (< 0.61 high, < 1.05 medium, else low); a real warning also
  reads low.
- `warnings` are codes, never silent: `RIYADH_STALE_DISTRICT` (the district's latest typed price is older than two
  quarters; `warning_vars.q` names it), `RIYADH_NO_DISTRICT_TYPE`, `SMALL_APARTMENT` (< 40 m²),
  `RIYADH_LARGE_PLOT` (≥ 2,000 m²), `JEDDAH_LARGE_PLOT` (≥ 5,000 m²), NYC apartment warnings. The price is unchanged;
  the range is wider and the result reads low confidence.
- `shap` lists each input's contribution in log price; `base_value` is the price before them.

## `POST /predict/riyadh`

| Field | Type | Notes |
|---|---|---|
| `latitude` | number | 23.5–26.0 |
| `longitude` | number | 45.5–48.0 |
| `property_type` | string | شقة, فيلا, قطعة أرض-سكنى, عمارة, or `apartment`, `villa`, `residential_plot` / `plot`, `building` |
| `area_sqm` | number | > 0 and ≤ 1,000,000 |
| `year`, `quarter` | integer | optional, 2018–2030 and 1–4 |

```bash
curl -s -X POST "$BASE/predict/riyadh" -H 'Content-Type: application/json' \
  -d '{"latitude": 24.7136, "longitude": 46.6753, "property_type": "apartment", "area_sqm": 150}'
```

```json
{
  "predicted_price_sqm": 8724, "predicted_total_sar": 1308600,
  "confidence_low_sar": 560098, "confidence_high_sar": 3057378,
  "confidence_low_sqm": 3733, "confidence_high_sqm": 20382,
  "interval_level": 0.8, "confidence_width": 1.9084,
  "interval_method": "mondrian split conformal, recency-weighted",
  "valuation_warnings": ["RIYADH_STALE_DISTRICT"], "district_data_quarter": "2023 Q3",
  "area_sqm": 150.0, "property_type": "شقة", "district_ar": "الورود",
  "model": "riyadh_v18_hybrid_plots", "r2_test": 0.7858, "medape_pct": 25.85,
  "spatial_features": {"dist_metro_m": 876.7, "metro_stations_1km": 2, …},
  "top_drivers": [{"feature": "district_type_encoded", "impact": 0.3414, "direction": "positive",
                   "description": "District type (encoded)", "contribution": 280364.0}, …],
  "shap_base_value": 455800.0
}
```

## `POST /predict` (New York City)

Required: `latitude` (40.4–40.95), `longitude` (−74.3 to −73.7), `gross_square_feet` (> 0, ≤ 10,000,000),
`building_age` (0–200), `bldgclass` (1–4 characters, e.g. `A1`, `D4`, `R4`), `borough` (1–5), `numfloors` (> 0,
≤ 200), `residential_units` (0–20,000). Optional: `land_square_feet`, FAR fields, prior sale, renovation,
`sale_year`/`sale_month`; see `/docs`. Query `explain=false` as above.

```bash
curl -s -X POST "$BASE/predict?explain=false" -H 'Content-Type: application/json' \
  -d '{"latitude": 40.6872, "longitude": -73.9418, "gross_square_feet": 2000, "building_age": 100,
       "bldgclass": "A1", "borough": 3, "numfloors": 2, "residential_units": 1}'
```

```json
{
  "predicted_price": 1800313, "price_per_sqft": 900, "price_per_sqm": 9690,
  "confidence_low": 1147425, "confidence_high": 2824695, "interval_level": 0.8,
  "model": "Stack v22 · 4-Model Ensemble", "r2_test": 0.6495, "medape_pct": 20.32,
  "valuation_method": "model", "unit_comparables": null,
  "borough_name": "Brooklyn", "bldgclass_description": "Two story detached - small or moderate",
  "nta_code": "BK0301", "market_calibration": 1.0327,
  "avm_qc": {"confidence_score": 79, "confidence_grade": "B", "segment_medape_pct": 21.3,
             "comparables_found": 672, "comparables_radius_m": 800, "sparse_market": false, "qc_flags": []},
  "valuation_warnings": [], "valuation_notes": [],
  "spatial_features": {"dist_subway_m": 815.0, "crime_rate_nta": 114.1, …},
  "top_drivers": [], "explained": false, …
}
```

Co-op and condo apartments (co-op D0 D4 C6 C8; condo R0–R4 R6 R9 RD RM RR) are priced from sales in the same building
and nearby same-type units: `valuation_method` reads `building_comparables` and `unit_comparables` describes them.

## Batches: `POST /batch/riyadh`, `POST /batch/jeddah`, `POST /batch`

A JSON array of up to 50 rows, each shaped like the single request (`/batch/riyadh` and `/batch/jeddah`: latitude,
longitude, property_type, area_sqm; `/batch`: the `/predict` body). More than 50 rows answers 400
`"Batch size limit is 50 properties."`. A row that fails does not fail the batch: it comes back as
`{"index": i, "error": "…"}`.

```bash
curl -s -X POST "$BASE/batch/jeddah" -H 'Content-Type: application/json' \
  -d '[{"latitude": 21.58, "longitude": 39.17, "property_type": "apartment", "area_sqm": 180}]'
```

```json
{"count": 1, "results": [{"index": 0, "predicted_price_sqm": 3987, "predicted_total_sar": 717690,
  "confidence_low_sar": 525786, "confidence_high_sar": 941187, "district_ar": "الفيصلية",
  "area_sqm": 180.0, "property_type": "apartment"}]}
```

`/batch/riyadh` rows add `confidence_low_sqm` / `confidence_high_sqm`; `/batch` (NYC) rows carry `predicted_price`,
`confidence_low`, `confidence_high`, `borough_name`, `bldgclass`, `valuation_method`, `valuation_warnings`,
`valuation_notes`.

## `GET /nearby` (New York City)

`lat`, `lon`, `radius_m` (default 800, capped at 5,000), `limit` (default 8, 1–100). Recorded sales within the radius,
nearest first; if none, the nearest `limit` sales.

```bash
curl -s "$BASE/nearby?lat=40.6892&lon=-73.9442&radius_m=800&limit=2"
```

```json
{"count": 2, "nearby": [{"address": "40 VAN BUREN STREET", "sale_price": 946973, "bldgclass": "B3",
  "gross_square_feet": 1914, "building_age": 127, "sale_date": "2025-07-09", "distance_m": 76,
  "latitude": 40.6898, "longitude": -73.9438}, …]}
```

## `GET /market/comps` (New York City only)

`lat`, `lon`. Finds the ZIP code of the point (OpenStreetMap Nominatim) and returns recent NYC Department of Finance
sales there, cached 24 h per ZIP. Points outside New York City answer 422 `"Coordinates must be inside New York
City."` (each new point costs calls to outside services). Counts toward the rate limit.

## `GET /health`

```json
{
  "status": "ok", "model_loaded": true, "spatial_loaded": true, "jeddah_loaded": true,
  "integrity": {"checked": true, "ok": true, "missing_files": [], "issues": []},
  "data_freshness": {
    "riyadh_district_type_lags": {"latest": "2026 Q2", "quarters_stale": 2, "alert_if_stale": true},
    "jeddah_district_type_lags": {"latest": "2026 Q3", "quarters_stale": 1, "alert_if_stale": true},
    "nyc_sales": {"latest": "2026 Q4", "latest_sale": "2026-10-30", "quarters_stale": 0, "alert_if_stale": false}, …
  },
  "libs": {…}, "timestamp": "…"
}
```

A source with `alert_if_stale: true` and `quarters_stale` above 2 is out of date. `scripts/monitoring/daily_check.py`
reads this endpoint every day.

## `GET /metrics`

The accuracy figures the app shows, per city (`nyc`, `riyadh`, `jeddah`) and `live_accuracy` (NYC out-of-time).
They are measured on sales the models never saw; see `/ui/method.html` for how.

## Limits and errors

| Status | When | Body |
|---|---|---|
| 400 | batch over 50 rows; invalid `Content-Length` | `{"detail": "Batch size limit is 50 properties."}` |
| 404 | unknown city or path | `{"detail": "Not found"}` |
| 413 | request body over 1 MB (checked before parsing) | `{"detail": "Request body over 1000 KB."}` |
| 422 | missing field, wrong type, out of range, not finite (`NaN`, `Infinity`, also as a raw JSON literal), outside coverage | FastAPI's list of errors, or one message |
| 429 | over 120 POST requests (and `/market/comps` calls) per minute from one visitor | `{"detail": "Too many requests; try again shortly."}` and a `Retry-After` header (seconds) |
| 500 | an unexpected failure | a generic message such as `{"detail": "Model prediction failed."}`; details stay in the server log |
| 503 | the models are still loading after a restart | `{"detail": "Model not loaded."}`; retry after a short wait |

A 422 for a bad field looks like this (Riyadh, area −5):

```json
{"detail": [{"type": "greater_than", "loc": ["area_sqm"], "msg": "Input should be greater than 0",
             "input": -5.0, "ctx": {"gt": 0.0}}]}
```

The rate limit counts each visitor separately (the first public address in `X-Forwarded-For`, read from the right)
and covers only POST requests and `/market/comps`; map layers, `/meta`, `/health` and `/metrics` are not limited.
On 429, wait the `Retry-After` seconds. For more than a few hundred properties, use the batch endpoints (50 per
request).

## Accuracy in one line per city

Typical error on recent sales the models never saw (median absolute percentage error): Riyadh about 24% on single
2026 deeds (district price cells 15%), Jeddah about 15% on 2026 Q2–Q3 deeds, New York City about 16% on 2026 sales
through this API. `/metrics` has the current figures and `/ui/method.html` explains them.
