"""/api/{city}/meta and /api/{city}/predict (spec v2 §4.4).

The predict route adapts the existing per-city handlers to one response shape:
{ prediction, low, high, currency, area_unit, area, price_per_unit, target,
  base_value, medape, model, region, shap: [{feature, value, contribution}],
  nearby: [{feature, value}], extras: {...city-only fields...} }
`contribution` is the raw log-space SHAP value (target = "log"): the UI shows it
as a percentage, expm1(c) — never as currency (trap 1).
"""
import math

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import ValidationError

from api.city_meta import CITIES, CITY_META, ROOT, UnifiedRequest, city_meta
from api.models import PredictRequest, RiyadhPredictRequest


def _num(values: dict, key: str, cast=float):
    """A form value as a number; None if blank. Raises ValueError for text, NaN or inf (-> 422)."""
    v = values.get(key)
    if v in (None, ""):
        return None
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"{key} must be a finite number")
    return cast(x) if cast is int else x


def _nyc_request(req: UnifiedRequest) -> PredictRequest:
    v = dict(req.values)
    meta = CITY_META["nyc"]
    if _num(v, "age", int) is None:            # optional fields (Phase 3): validated defaults
        v["age"] = meta["age_default_by_region"].get(str(req.region or ""), 75)
    typ = next((p for p in meta["property_types"] if p["id"] == (req.property_type or "").upper()), None)
    for k in ("floors", "units"):
        if _num(v, k) is None:
            v[k] = (typ or {}).get("defaults", {}).get(k, 2 if k == "floors" else 1)
    body = {
        "latitude": req.latitude, "longitude": req.longitude,
        "gross_square_feet": _num(v, "area"), "building_age": _num(v, "age", int),
        "bldgclass": (v.get("bldgclass") or req.property_type).upper(),
        "borough": int(req.region) if req.region else None,
        "numfloors": _num(v, "floors"), "residential_units": _num(v, "units", int),
        "land_square_feet": _num(v, "land"), "renovated_since_2018": _num(v, "renovated", int),
        "prior_sale_price": _num(v, "prior"),
    }
    if body["prior_sale_price"] is not None:
        body["has_prior_sale"] = 1
    return PredictRequest(**{k: x for k, x in body.items() if x is not None})


def _riyadh_request(req: UnifiedRequest) -> RiyadhPredictRequest:
    body = {"latitude": req.latitude, "longitude": req.longitude, "property_type": req.property_type,
            "area_sqm": _num(req.values, "area"), "year": _num(req.values, "year", int)}
    return RiyadhPredictRequest(**{k: x for k, x in body.items() if x is not None})


def _explanation(raw: dict, nyc: bool) -> list:
    """Log contributions that add up: base x e^(sum) = prediction. The API returns only the top
    drivers, and NYC's market calibration is applied after the model, so both get their own row."""
    rows = [{"feature": d["feature"], "value": d["value"], "contribution": d["impact"]} for d in raw.get("top_drivers", [])]
    pred = raw["predicted_price"] if nyc else raw.get("predicted_total_sar")
    base = raw.get("shap_base_value")
    if not rows or not base or not pred or base <= 0 or pred <= 0:
        return rows
    f = float(raw.get("market_calibration") or 1.0)
    if nyc and abs(math.log(f)) > 1e-4:
        rows.append({"feature": "market_calibration", "value": f, "contribution": round(math.log(f), 6)})
    rest = math.log(pred / base) - sum(r["contribution"] for r in rows)
    if abs(rest) > 0.005:
        rows.append({"feature": "other_factors", "value": 0, "contribution": round(rest, 6)})
    return rows


def _shape(city: str, raw: dict, req: UnifiedRequest) -> dict:
    meta = CITY_META[city]
    nyc = city == "nyc"
    return {
        "city": city, "target": "log", "currency": meta["currency"], "area_unit": meta["area_unit"],
        "prediction": raw["predicted_price"] if nyc else raw["predicted_total_sar"],
        "low": raw["confidence_low"] if nyc else raw["confidence_low_sar"],
        "high": raw["confidence_high"] if nyc else raw["confidence_high_sar"],
        "price_per_unit": raw["price_per_sqft"] if nyc else raw["predicted_price_sqm"],
        "area": float(req.values.get("area") or 0) if nyc else raw["area_sqm"],
        "base_value": raw.get("shap_base_value"),
        "medape": raw["medape_pct"], "model": raw["model"], "interval_level": raw.get("interval_level"), "label_width": raw.get("confidence_width"),
        "region": raw.get("borough_name") if nyc else raw.get("district_ar"),
        "warnings": list(raw.get("valuation_warnings") or []),
        "notes": list(raw.get("valuation_notes") or []),
        "warning_vars": ({"n": (raw.get("unit_comparables") or {}).get("building_sales"),
                          "addr": (raw.get("unit_comparables") or {}).get("building_address")}
                         if raw.get("unit_comparables") else
                         {"q": raw["district_data_quarter"]} if raw.get("district_data_quarter") else {}),
        "shap": _explanation(raw, nyc),
        "explained": bool(raw.get("explained", True)),
        "nearby": [{"feature": k, "value": v} for k, v in (raw.get("spatial_features") or {}).items()],
        "extras": {k: raw.get(k) for k in ("avm_qc", "asking_price_total", "asking_price_psqm",
                                           "asking_spread_pct", "asking_price_source") if raw.get(k) is not None},
    }


JEDDAH_TYPES = {"apartment": "apartment", "residential_plot": "plot"}


def predict_jeddah(model, req: UnifiedRequest, explain: bool = True) -> dict:
    """Jeddah Stack v1 (models/jeddah.py). 503 if not loaded, 422 for a bad type/area or a point outside coverage."""
    if model is None:
        raise HTTPException(status_code=503, detail="Jeddah model not loaded")
    try:
        typ, area = JEDDAH_TYPES.get(req.property_type), _num(req.values, "area")
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="area must be a number") from None
    field = CITY_META["jeddah"]["fields"][0]
    if typ is None:
        raise HTTPException(status_code=422, detail=f"property_type must be one of {sorted(JEDDAH_TYPES)}")
    if area is None or not field["min"] <= area <= field["max"]:
        raise HTTPException(status_code=422, detail=f"area must be between {field['min']} and {field['max']} m2")
    try:
        return model.predict(req.latitude, req.longitude, typ, area, explain=explain)
    except LookupError:
        raise HTTPException(status_code=422, detail="Location is outside Jeddah coverage") from None


def build_router(predict_nyc, predict_riyadh, get_jeddah=lambda: None) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["Unified (v2)"])

    @router.get("/{city}/meta")
    def meta(city: str):
        return city_meta(city)

    @router.get("/{city}/outline")
    def outline(city: str):
        """Dissolved city boundary (red out-of-coverage mask). 404 if the city has none."""
        f = CITY_META.get(city, {}).get("coverage", {}).get("outline_file")
        if not f or not (ROOT / f).exists():
            raise HTTPException(status_code=404, detail="No outline for this city")
        return FileResponse(ROOT / f, media_type="application/geo+json")

    @router.post("/{city}/predict")
    def predict(city: str, req: UnifiedRequest, explain: bool = True):
        """explain=false: price first (NYC explanation starts in the background; ask again with explain=true)."""
        if city not in CITIES:
            raise HTTPException(status_code=404, detail=f"Unknown city '{city}'")
        if city == "jeddah":
            return _shape(city, predict_jeddah(get_jeddah(), req, explain), req)
        try:
            inner = _nyc_request(req) if city == "nyc" else _riyadh_request(req)
        except ValidationError as e:
            raise HTTPException(status_code=422, detail=e.errors(include_url=False)) from None
        except (TypeError, ValueError) as e:       # a form value that is not a finite number
            raise HTTPException(status_code=422, detail=str(e) if "finite" in str(e) else "invalid number") from None
        raw = predict_nyc(inner, explain=explain) if city == "nyc" else predict_riyadh(inner)
        raw = raw.model_dump() if hasattr(raw, "model_dump") else raw
        return _shape(city, raw, req)

    return router
