"""City facts + unified API for the v2 frontend (spec v2 §4.1, §4.4).

GET  /api/{city}/meta     property types (validated against the trained model's
                          categories), form fields, examples, map layers, model stats.
POST /api/{city}/predict  one response shape for both cities; wraps the existing
                          /predict and /predict/riyadh handlers (models untouched).

Display strings are NOT here: the frontend looks up labels in i18n/{en,ar}.json by id.
"""
import json
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent

# ── Per-city facts (ids only; labels live in i18n) ───────────────────────────
CITY_META = {
    "nyc": {
        "currency": "USD", "area_unit": "sqft", "currency_svg_sign": False,
        "coverage": {"bbox": [[40.47, -74.27], [40.93, -73.68]], "polygons": "/layers/nta",
                     "region_prop": "borocode", "outline": "/api/nyc/outline",
                     "outline_file": "data/processed/coverage_outline_nyc.geojson"},
        "regions": ["1", "2", "3", "4", "5"],
        "choropleth": "/layers/nta",
        "geocoder": {"suffix": ", New York City", "countrycodes": "us", "viewbox": "-74.26,40.47,-73.70,40.92"},
        "property_types": [  # chips shown; each must be a trained building class
            {"id": "A1", "icon": "house", "defaults": {"floors": 2, "units": 1}},
            {"id": "A5", "icon": "house", "defaults": {"floors": 3, "units": 1}},
            {"id": "B2", "icon": "house", "defaults": {"floors": 2, "units": 2}},
            {"id": "C0", "icon": "building", "defaults": {"floors": 3, "units": 3}},
            {"id": "C1", "icon": "building", "defaults": {"floors": 4, "units": 5}},
            {"id": "R1", "icon": "building-2", "defaults": {"floors": 4, "units": 1}},
            {"id": "D4", "icon": "building-2", "defaults": {"floors": 12, "units": 1}},
            {"id": "C6", "icon": "building-2", "defaults": {"floors": 6, "units": 1}},
            {"id": "S1", "icon": "store", "defaults": {"floors": 2, "units": 1}},
        ],
        "fields": [
            {"id": "area", "kind": "number", "unit": "area", "min": 100, "max": 500000, "required": True, "placeholder": 1800},
        ],
        # Optional since Phase 3 (2026-12-11): left blank, age = the borough's median building age
        # (sales before 2026) and floors/units = the type's defaults. 1,499 unseen Jul–Oct 2026
        # building sales: MedAPE 16.58% with the real values, 16.77% with all three defaulted.
        "age_default_by_region": {"1": 72, "2": 81, "3": 93, "4": 75, "5": 50},
        "more_fields": [
            {"id": "age", "kind": "number", "unit": "years", "min": 0, "max": 200, "placeholder": 55, "int": True},
            {"id": "floors", "kind": "number", "min": 1, "max": 120, "int": True},
            {"id": "units", "kind": "number", "min": 0, "max": 2000, "int": True},
            {"id": "bldgclass", "kind": "bldgclass"},
            {"id": "land", "kind": "number", "unit": "area", "min": 0, "max": 2000000},
            {"id": "renovated", "kind": "select", "options": ["", "1", "0"]},
            {"id": "prior", "kind": "number", "unit": "currency", "min": 0, "max": 500000000},
        ],
        "examples": [
            {"id": "nyc1", "lat": 40.6892, "lon": -73.9442, "region": "3", "type": "A1", "values": {"area": 1800, "age": 55}},
            {"id": "nyc2", "lat": 40.7589, "lon": -73.9851, "region": "1", "type": "D4", "values": {"area": 950, "age": 40, "floors": 12}},
            {"id": "nyc3", "lat": 40.7282, "lon": -73.7949, "region": "4", "type": "A1", "values": {"area": 1600, "age": 70}},
        ],
        "overlays": [
            ("psf", "price_psf", "price", "money", False), ("hotness", "price_appreciation", "price", "percent", False),
            ("income", "median_income_nta", "area", "money", False), ("transit", "dist_subway_m", "area", "distance", True),
            ("crime", "crime_rate_nta", "area", "dec1", True), ("noise", "noise_density_nta", "area", "dec1", True),
            ("air", "pm25_mean", "area", "dec2", True), ("no2", "no2_mean", "area", "dec2", True),
            ("trees", "tree_count_200m", "area", "count", False), ("rats", "rat_density_nta", "area", "dec2", True),
            ("heat311", "heat_density_nta", "area", "dec2", True), ("hpd", "hpd_viol_rate_nta", "area", "dec2", True),
            ("livability", "livability_complaint_rate", "area", "dec1", True), ("population", "population_2020", "area", "count", False),
            ("bldgage", "building_age", "area", "years", False), ("airbnb", "airbnb_count_500m", "area", "count", False),
            ("restaurant", "poi_restaurant_500m", "area", "count", False), ("nightlife", "poi_nightlife_500m", "area", "count", False),
        ],
        "activity": [{"id": "sales_activity", "kind": "heatmap", "url": "/layers/nyc-heatmap"},
                     {"id": "sales", "kind": "sales", "url": "/sales/tile", "grid": {"tile": 0.05, "min_lat": 40.45, "min_lon": -74.30}}],
        "market": {"nearby_sales": "/nearby", "comps": "/market/comps", "bldgclasses": "/bldgclasses"},
        "batch": {"endpoint": "/batch",
                  "response": {"value": "predicted_price", "low": "confidence_low", "high": "confidence_high", "place": "borough_name"},
                  "required": ["latitude", "longitude", "gross_square_feet", "building_age", "bldgclass", "borough", "numfloors", "residential_units"],
                  "optional": ["land_square_feet", "has_elevator", "is_condo", "is_multifamily", "is_single_fam", "builtfar", "residfar",
                               "prior_sale_price", "has_prior_sale", "is_flip", "renovated_since_2018"],
                  "text": ["bldgclass"], "int": ["building_age", "borough", "residential_units"], "region_column": "borough",
                  "example": [[40.7580, -73.9855, 1200, 45, "R4", 1, 12, 1], [40.6782, -73.9442, 900, 70, "A1", 3, 2, 1],
                              [40.7282, -73.7949, 2400, 30, "D4", 4, 6, 4], [40.8448, -73.8648, 1800, 55, "B1", 2, 3, 2],
                              [40.5795, -74.1502, 1600, 85, "A2", 5, 2, 1]]},
        "meta_file": "meta.json",
    },
    "riyadh": {
        "currency": "SAR", "area_unit": "m2", "currency_svg_sign": True,
        "coverage": {"bbox": [[24.35, 46.30], [25.10, 47.20]], "outline": "/api/riyadh/outline",
                     "outline_file": "data/processed/coverage_outline_riyadh.geojson"},
        "regions": [],
        "choropleth": "/layers/district",
        "geocoder": {"suffix": ", Riyadh, Saudi Arabia", "countrycodes": "sa", "viewbox": "46.30,24.35,47.20,25.10"},
        # ids are the trained segment_by_type categories. Building is not offered since v17 (2026-12-18):
        # without Suhail there are 13 building rows in training and no open typed building deeds to measure it.
        "property_types": [
            {"id": "apartment", "icon": "building-2"}, {"id": "villa", "icon": "house"},
            {"id": "residential_plot", "icon": "land-plot"},
        ],
        "fields": [{"id": "area", "kind": "number", "unit": "area", "min": 20, "max": 20000, "required": True, "placeholder": 300}],
        "more_fields": [{"id": "year", "kind": "number", "min": 2018, "max": 2030, "int": True, "placeholder": 2026}],
        "examples": [
            {"id": "ruh1", "lat": 24.7136, "lon": 46.6753, "type": "villa", "values": {"area": 300}},
            {"id": "ruh2", "lat": 24.6877, "lon": 46.7219, "type": "apartment", "values": {"area": 150}},
            {"id": "ruh3", "lat": 24.7743, "lon": 46.7382, "type": "residential_plot", "values": {"area": 600}},
        ],
        "overlays": [
            ("apt_price", "district_median_price_sqm", "price", "money", False), ("price_trend", "district_price_trend_slope", "price", "signed", False),
            ("price_index", "rei_residential_qtr_idx", "price", "dec1", False), ("metro_access", "dist_metro_m", "area", "distance", True),
            ("metro_density", "metro_stations_1km", "area", "count", False), ("bus_access", "bus_stops_500m", "area", "count", False),
            ("commercial", "commercial_count_1km", "area", "count", False), ("connectivity", "riyadh_connectivity_score", "area", "dec0", False),
            ("air_quality", "air_quality_score", "area", "dec0", False), ("air_no2", "no2_nearest_mean", "area", "dec1", True),
            ("rent", "rent_apartment_psqm", "price", "money", False), ("price_to_rent", "price_to_rent", "price", "years", False),
            ("growth_5y", "growth_5y", "price", "percent", False),
        ],
        "activity": [],   # transactions heatmap removed 2026-12-18: it was built from Suhail deals (terms forbid using its data)
        "market": {"district_trend": "/riyadh/district-trend"},
        "batch": {"endpoint": "/batch/riyadh",
                  "response": {"value": "predicted_total_sar", "low": "confidence_low_sar", "high": "confidence_high_sar", "place": "district_ar"},
                  "required": ["latitude", "longitude", "property_type", "area_sqm"],
                  "optional": ["year", "quarter"], "text": ["property_type"], "int": ["year", "quarter"],
                  "type_values": ["شقة", "فيلا", "قطعة أرض-سكنى"],
                  "example": [[24.7500, 46.6800, "شقة", 150], [24.8000, 46.7200, "فيلا", 400], [24.6900, 46.7100, "شقة", 120],
                              [24.7200, 46.6500, "قطعة أرض-سكنى", 600], [24.7800, 46.7500, "قطعة أرض-سكنى", 800]]},
        "meta_file": "riyadh_meta.json",
    },
    # Jeddah Stack v1 (2026-12-19, local launch build): MOJ deeds + REGA + OSM district polygons. MOJ files carry no
    # type outside 2023 Q1, so villas are filed with plots: only apartment and plot are offered.
    "jeddah": {
        "currency": "SAR", "area_unit": "m2", "currency_svg_sign": True,
        "coverage": {"bbox": [[21.20, 38.95], [22.02, 39.42]], "polygons": "/layers/jeddah-district",
                     "outline": "/api/jeddah/outline", "outline_file": "data/processed/coverage_outline_jeddah.geojson"},
        "regions": [],
        "choropleth": "/layers/jeddah-district",
        "geocoder": {"suffix": ", Jeddah, Saudi Arabia", "countrycodes": "sa", "viewbox": "38.95,21.20,39.42,22.02"},
        "property_types": [{"id": "apartment", "icon": "building-2"}, {"id": "residential_plot", "icon": "land-plot"}],
        "fields": [{"id": "area", "kind": "number", "unit": "area", "min": 40, "max": 20000, "required": True, "placeholder": 180}],
        "more_fields": [],
        "examples": [
            {"id": "jed1", "lat": 21.5890, "lon": 39.1440, "type": "apartment", "values": {"area": 180}},
            {"id": "jed2", "lat": 21.7600, "lon": 39.1300, "type": "residential_plot", "values": {"area": 600}},
            {"id": "jed3", "lat": 21.5500, "lon": 39.1800, "type": "apartment", "values": {"area": 140}},
        ],
        "overlays": [("jed_apt_price", "apt_price_sqm", "price", "money", False),
                     ("jed_plot_price", "plot_price_sqm", "price", "money", False),
                     ("jed_deeds", "deeds_1y", "area", "count", False)],
        "activity": [],
        "market": {},
        "batch": {"endpoint": "/batch/jeddah",
                  "response": {"value": "predicted_total_sar", "low": "confidence_low_sar", "high": "confidence_high_sar", "place": "district_ar"},
                  "required": ["latitude", "longitude", "property_type", "area_sqm"],
                  "optional": [], "text": ["property_type"], "int": [],
                  "type_values": ["apartment", "residential_plot"],
                  "example": [[21.5890, 39.1440, "apartment", 180], [21.7600, 39.1300, "residential_plot", 600],
                              [21.5500, 39.1800, "apartment", 140]]},
        "meta_file": "jeddah_meta.json",
    },
}
CITIES = tuple(CITY_META)


def _model_stats(city: str) -> dict:
    m = json.loads((ROOT / "models" / CITY_META[city]["meta_file"]).read_text())
    if city == "nyc":
        s = m.get("stack", {})
        return {"name": "Stack v22", "r2": s.get("r2_holdout"), "medape": s.get("medape_holdout"),
                "features": len(m.get("feature_names", [])),
                # bldgclass_classes is empty in meta.json; the trained target encoding
                # (one mean per building class seen in training) is the real category list
                "categories": set(m.get("bldgclass_means", {}))}
    if city == "jeddah":
        return {"name": "Jeddah Stack v1", "r2": None, "medape": m.get("holdout_medape_pct"),
                "features": len(m.get("feature_names", [])),
                "categories": {"residential_plot" if t == "plot" else t for t in m.get("segment_by_type", {})}}
    return {"name": "Stack v18 hybrid (plots + time-adjusted price)" if m.get("plots_model") else "Stack v18", "r2": m.get("holdout_r2"), "medape": m.get("holdout_medape_pct"),
            "features": len(m.get("feature_names", [])),
            # segment_by_type = holdout metrics per type; v14's 2026 holdout had no villa deals, but the
            # model has the is_villa flag (trained on 2018-25 villas; REGA Q1 2026 check 4,508 vs 4,460 SAR/m2)
            "categories": set(m.get("segment_by_type", {})) | {f[3:] for f in m.get("feature_names", []) if f.startswith("is_")}}


def _json(name: str) -> dict:
    try:
        return json.loads((ROOT / "data" / "processed" / name).read_text())
    except (OSError, ValueError):
        return {}


def _tiles(city: str, stats: dict) -> list[dict]:
    """The landing card's figures, each with what it was measured on (the i18n key says it):
    NYC training holdout and newer out-of-time sales, Riyadh district cells and single deeds,
    Jeddah 2026 deeds and their district-median baseline. A figure that does not exist is left out."""
    out = []
    if city == "nyc":
        t = _json("nyc_market_calibration.json").get("temporal_check", {})
        out = [{"id": "nyc_test", "value": stats.get("medape"), "fmt": "pct"},
               {"id": "nyc_live", "value": t.get("medape_after"), "fmt": "pct", "n": t.get("test_rows")}]
    elif city == "riyadh":
        d = _json("riyadh_accuracy.json").get("deeds", {})
        out = [{"id": "riyadh_cells", "value": stats.get("medape"), "fmt": "pct"},
               {"id": "riyadh_deeds", "value": d.get("medape_pct"), "fmt": "pct", "n": d.get("n")}]
    elif city == "jeddah":
        m = json.loads((ROOT / "models" / CITY_META[city]["meta_file"]).read_text())
        out = [{"id": "jeddah_deeds", "value": stats.get("medape"), "fmt": "pct", "n": m.get("holdout_n")},
               {"id": "jeddah_base", "value": m.get("holdout_baseline_medape_pct"), "fmt": "pct"}]
    out.append({"id": "r2", "value": stats.get("r2"), "fmt": "r2"} if stats.get("r2") is not None
               else {"id": "features", "value": stats.get("features"), "fmt": "int"})
    return [x for x in out if x["value"] is not None]


def city_meta(city: str) -> dict:
    """Public meta for one city. Property types not in the trained model are dropped."""
    if city not in CITY_META:
        raise HTTPException(status_code=404, detail=f"Unknown city '{city}'")
    if not (ROOT / "models" / CITY_META[city]["meta_file"]).exists():
        raise HTTPException(status_code=503, detail=f"Model for '{city}' not loaded")
    c, stats = CITY_META[city], _model_stats(city)
    cats = stats.pop("categories")
    out = {k: v for k, v in c.items() if k not in ("meta_file", "overlays")}
    out["coverage"] = {k: v for k, v in c["coverage"].items() if k != "outline_file"}
    out["id"], out["target"], out["model"] = city, "log", stats
    stats["tiles"] = _tiles(city, stats)
    out["property_types"] = [p for p in c["property_types"] if p["id"] in cats]
    out["overlays"] = [{"id": i, "key": k, "group": g, "format": f, "invert": inv} for i, k, g, f, inv in c["overlays"]]
    return out


# ── Unified predict ──────────────────────────────────────────────────────────
class UnifiedRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    property_type: str = Field(..., max_length=40, description="An id from /api/{city}/meta property_types")
    values: dict = Field(default_factory=dict, description="Field id → value (see meta fields)")
    region: str | None = Field(None, max_length=8, description="Region code (NYC borough) when the city has regions")


def _base_value(prediction: float, total_log) -> float | None:
    """log1p(pred) = log1p(base) + Σ SHAP  →  base (same units as prediction)."""
    if total_log is None or prediction <= 0:
        return None
    return float(np.expm1(np.log1p(prediction) - total_log))
