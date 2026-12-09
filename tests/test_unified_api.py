"""v2 unified API: /api/{city}/meta and /api/{city}/predict (spec v2 §4.4)."""
import math

import pytest

SHAPE = {"prediction", "low", "high", "currency", "area_unit", "price_per_unit", "target", "base_value", "shap", "nearby"}
REQS = {
    "nyc": {"latitude": 40.6892, "longitude": -73.9442, "property_type": "A1", "region": "3",
            "values": {"area": 1800, "age": 55, "floors": 2, "units": 1}},
    "riyadh": {"latitude": 24.7136, "longitude": 46.6753, "property_type": "villa", "values": {"area": 300}},
}


@pytest.mark.parametrize("city", ["nyc", "riyadh"])
def test_meta_types_are_trained_categories(client, city):
    m = client.get(f"/api/{city}/meta").json()
    assert m["target"] == "log" and m["property_types"], m
    assert {"currency", "area_unit", "fields", "examples", "overlays", "model"} <= set(m)


@pytest.mark.parametrize("city", ["nyc", "riyadh"])
def test_predict_shape_and_log_contributions(client, city):
    r = client.post(f"/api/{city}/predict", json=REQS[city])
    assert r.status_code == 200, r.text
    d = r.json()
    assert SHAPE <= set(d)
    assert d["low"] <= d["prediction"] <= d["high"]
    assert d["shap"] and all(abs(s["contribution"]) < 3 for s in d["shap"]), "contributions must be log-space"
    # base + all SHAP (log space) recovers the prediction; top drivers alone get close
    assert 0 < d["base_value"] < d["prediction"] * 3 and math.isfinite(d["base_value"])


def test_unified_matches_legacy_endpoint(client):
    legacy = client.post("/predict/riyadh", json={"latitude": 24.7136, "longitude": 46.6753,
                                                  "property_type": "villa", "area_sqm": 300}).json()
    unified = client.post("/api/riyadh/predict", json=REQS["riyadh"]).json()
    assert unified["prediction"] == legacy["predicted_total_sar"]


def test_unknown_city_404(client):
    assert client.get("/api/paris/meta").status_code == 404
    assert client.post("/api/paris/predict", json=REQS["nyc"]).status_code == 404


def test_riyadh_villa_offered_and_unadjusted(client):
    """v14's holdout had no villa deals (no segment metric), but villa is a trained type: offered,
    priced, and carries no size adjustment (fitted on deals; none for villas)."""
    types = [p["id"] for p in client.get("/api/riyadh/meta").json()["property_types"]]
    assert "villa" in types
    r = client.post("/api/riyadh/predict", json={"latitude": 24.7136, "longitude": 46.6753,
                                                 "property_type": "villa", "values": {"area": 300}}).json()
    assert r["prediction"] > 0
    assert all(s["feature"] != "size_adjustment" for s in r["shap"])
    assert r["medape"] is None          # no villa holdout: other types' error is not shown as the villa's
    apt = client.post("/api/riyadh/predict", json={"latitude": 24.7136, "longitude": 46.6753,
                                                   "property_type": "apartment", "values": {"area": 130}}).json()
    assert apt["medape"] > 0


@pytest.mark.parametrize("city,body", [
    ("nyc", {"latitude": 40.6892, "longitude": -73.9442, "property_type": "A1", "region": "3",
             "values": {"area": 1800, "age": 55, "floors": 2, "units": 1}}),
    ("riyadh", {"latitude": 24.7136, "longitude": 46.6753, "property_type": "apartment", "values": {"area": 60}}),
    ("riyadh", {"latitude": 24.7136, "longitude": 46.6753, "property_type": "villa", "values": {"area": 300}}),
])
def test_explanation_adds_up(client, city, body):
    """base x e^(sum of contributions) = prediction: top drivers + NYC market calibration + all other factors."""
    import math
    r = client.post(f"/api/{city}/predict", json=body).json()
    assert abs(math.log(r["prediction"] / r["base_value"]) - sum(s["contribution"] for s in r["shap"])) < 0.006
