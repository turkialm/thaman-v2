"""Jeddah Stack v1 (models/jeddah.py): unified endpoints, exact stack SHAP, coverage, batch, labels, pinned prices.

Skipped where the model pickle is absent (it comes from the thaman-models hub; CI checkouts have none)."""
import json
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not (ROOT / "models/jeddah_stack.pkl").exists(), reason="Jeddah model pickle not present")
META = json.loads((ROOT / "models/jeddah_meta.json").read_text(encoding="utf-8")) if (ROOT / "models/jeddah_meta.json").exists() else {}
EXAMPLES = [
    {"latitude": 21.5890, "longitude": 39.1440, "property_type": "apartment", "values": {"area": 180}},
    {"latitude": 21.7600, "longitude": 39.1300, "property_type": "residential_plot", "values": {"area": 600}},
    {"latitude": 21.5500, "longitude": 39.1800, "property_type": "apartment", "values": {"area": 140}},
]
# Pinned 2026-12-22 on Jeddah Stack v1, L1 loss (jeddah_v1_l1; ±5%, like tests/test_regression.py); re-pin after a
# retrain. Squared-error v1 (2026-12-19): 986501, 1842672, 524481.
PINNED = {0: 954641, 1: 1942285, 2: 527959}


def test_meta_offers_apartment_and_plot(client):
    m = client.get("/api/jeddah/meta").json()
    assert [p["id"] for p in m["property_types"]] == ["apartment", "residential_plot"]
    assert m["model"]["name"] == "Jeddah Stack v1" and m["model"]["features"] == 15
    assert m["currency"] == "SAR" and m["area_unit"] == "m2"


@pytest.mark.parametrize("i", range(len(EXAMPLES)))
def test_predict_shape_and_exact_shap(client, i):
    r = client.post("/api/jeddah/predict", json=EXAMPLES[i])
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["city"] == "jeddah" and d["region"], d
    assert d["low"] < d["prediction"] < d["high"]
    assert abs(d["price_per_unit"] * d["area"] - d["prediction"]) <= d["area"]
    # exact stack SHAP: base x e^(sum of all groups) = prediction (six groups, all returned)
    total = sum(s["contribution"] for s in d["shap"])
    assert len(d["shap"]) == 6
    assert math.isclose(d["base_value"] * math.exp(total), d["prediction"], rel_tol=2e-3)
    if PINNED[i] is not None:
        assert abs(d["prediction"] / PINNED[i] - 1) < 0.05, d["prediction"]


def test_explain_false_is_same_price(client):
    a = client.post("/api/jeddah/predict", json=EXAMPLES[0]).json()
    b = client.post("/api/jeddah/predict?explain=false", json=EXAMPLES[0]).json()
    assert a["prediction"] == b["prediction"] and b["shap"] == []


@pytest.mark.parametrize("body,detail", [
    ({"latitude": 21.30, "longitude": 39.60, "property_type": "apartment", "values": {"area": 150}}, "outside"),   # desert east
    ({"latitude": 21.5890, "longitude": 39.1440, "property_type": "villa", "values": {"area": 300}}, "property_type"),
    ({"latitude": 21.5890, "longitude": 39.1440, "property_type": "apartment", "values": {"area": 5}}, "area"),
    ({"latitude": 21.5890, "longitude": 39.1440, "property_type": "apartment", "values": {"area": "abc"}}, "area"),
])
def test_rejects_bad_requests(client, body, detail):
    r = client.post("/api/jeddah/predict", json=body)
    assert r.status_code == 422 and detail in r.text, r.text


def test_district_layer_and_outline(client):
    gj = client.get("/layers/jeddah-district").json()
    assert len(gj["features"]) >= 50 and all(f["properties"]["name_ar"] for f in gj["features"])
    o = client.get("/api/jeddah/outline").json()
    assert o["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_batch_matches_single(client):
    rows = [{"latitude": e["latitude"], "longitude": e["longitude"], "property_type": e["property_type"],
             "area_sqm": e["values"]["area"]} for e in EXAMPLES] + [{"latitude": 21.3, "longitude": 39.6, "property_type": "apartment", "area_sqm": 150}]
    res = client.post("/batch/jeddah", json=rows).json()["results"]
    single = client.post("/api/jeddah/predict", json=EXAMPLES[0]).json()
    assert res[0]["predicted_total_sar"] == single["prediction"]
    assert "error" in res[-1]


def test_returned_features_have_labels(client):
    src = (ROOT / "frontend/shared/features.js").read_text(encoding="utf-8")
    labels = set(re.findall(r"^\s*([a-z0-9_]+)\s*:\s*F\(", src, re.M))
    names = set()
    for e in EXAMPLES:
        d = client.post("/api/jeddah/predict", json=e).json()
        names |= {s["feature"] for s in d["shap"]} | {n["feature"] for n in d["nearby"]}
    assert names - {"other_factors"} <= labels, names - labels


def test_serving_tables_are_point_in_time():
    """Serving reads the quarter after the last data quarter; every lag is from that quarter or earlier."""
    t = META["tables"]
    assert t["serve_quarter"] > t["data_quarter"] == META["trained_through_quarter"]
    for dd in t["districts"].values():
        for ty in dd["types"].values():
            assert ty["last_q"] is None or ty["last_q"] <= t["data_quarter"]


def test_health_reports_jeddah_freshness(client):
    f = client.get("/health").json()["data_freshness"]["jeddah_district_type_lags"]
    assert f["alert_if_stale"] and f["latest"] == f"{META['tables']['data_quarter'] // 10} Q{META['tables']['data_quarter'] % 10}"


def test_examples_are_inside_coverage(client):
    """The UI skips the polygon check for /meta examples (main.js setLocation known=...): they must be covered."""
    for city in ("jeddah", "riyadh", "nyc"):
        for e in client.get(f"/api/{city}/meta").json()["examples"]:
            body = {"latitude": e["lat"], "longitude": e["lon"], "property_type": e["type"], "values": e["values"]}
            if e.get("region"):
                body["region"] = e["region"]
            assert client.post(f"/api/{city}/predict?explain=false", json=body).status_code == 200, (city, e["id"])


def test_rare_size_warnings(client):
    """Sizes the open deeds barely cover read as low confidence, price unchanged (research_notes/monotone_2026-12)."""
    big = client.post("/api/jeddah/predict", json={**EXAMPLES[1], "values": {"area": 6000}}).json()
    usual = client.post("/api/jeddah/predict", json=EXAMPLES[1]).json()
    assert "JEDDAH_LARGE_PLOT" in big["warnings"]        # Jeddah's form refuses apartments under 40 m2 already
    assert not {"JEDDAH_LARGE_PLOT", "SMALL_APARTMENT"} & set(usual["warnings"])
    ry = client.post("/api/riyadh/predict", json={"latitude": 24.7136, "longitude": 46.6753, "property_type": "apartment",
                                                  "values": {"area": 30}}).json()
    rp = client.post("/api/riyadh/predict", json={"latitude": 24.7136, "longitude": 46.6753,
                                                  "property_type": "residential_plot", "values": {"area": 2500}}).json()
    assert "SMALL_APARTMENT" in ry["warnings"] and "RIYADH_LARGE_PLOT" in rp["warnings"]
