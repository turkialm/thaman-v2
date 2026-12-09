"""NYC train/serve skew guards (2026-12-09 audit). Each of these was silently wrong at serving:
NTA point-in-polygon always returned None (column renamed in the boundary file), NTA lags always
missed (maps end 2025 Q3), derived features were never computed, years_since_renovation was 0."""
import numpy as np
import pytest

import api.main as M

UWS, SI = (40.7831, -73.9712, 1), (40.5795, -74.1502, 5)


def _vector(client, lat, lon, borough, bldgclass="A1"):
    sc, seen = M._scorer, []
    orig = sc._predict_from_array
    sc._predict_from_array = lambda Xv: (seen.append(np.asarray(Xv)[0].copy()), orig(Xv))[1]
    try:
        r = client.post("/predict", json={"latitude": lat, "longitude": lon, "gross_square_feet": 1800,
                                          "building_age": 55, "bldgclass": bldgclass, "borough": borough,
                                          "numfloors": 2, "residential_units": 1})
        assert r.status_code == 200
    finally:
        sc._predict_from_array = orig
    return dict(zip(sc.feature_names, seen[0]))


def test_nta_point_in_polygon_resolves(client):
    sp = M._spatial
    assert sp._nta_for_point(40.7831, -73.9712) == "MN0702"
    assert sp._nta_for_point(40.5795, -74.1502) is not None


def test_nta_level_features_vary_by_location(client):
    a, b = _vector(client, *UWS), _vector(client, *SI)
    for f in ("crime_rate_nta", "median_income_nta", "nta_lag1q_median_psf", "tree_count_200m", "pm25_mean"):
        assert a[f] != b[f], f"{f} identical in Upper West Side and Staten Island"


def test_derived_features_match_training_formulas(client):
    v = _vector(client, *UWS)
    assert v["sqft_per_floor"] == pytest.approx(900.0)
    assert v["log_sqft_x_floors"] == pytest.approx(np.log1p(1800) * np.log1p(2), rel=1e-5)
    assert v["density_index"] == pytest.approx(1 / 1800 * 1000, rel=1e-5)
    assert v["years_since_renovation"] == 55        # training fallback: building age


def test_nta_lags_are_not_the_city_constant(client):
    meta = M._scorer.meta
    g = meta["nta_lag_q_globals"]["median_psf"]
    assert _vector(client, *UWS)["nta_lag1q_median_psf"] != pytest.approx(g)


def test_market_calibration_scales_price_and_range(client):
    import json
    from pathlib import Path
    off = json.loads((Path(__file__).resolve().parent.parent / "data/processed/nyc_market_calibration.json")
                     .read_text())["offsets"]
    r = client.post("/predict", json={"latitude": 40.8, "longitude": -73.95, "gross_square_feet": 1800,
                                      "building_age": 55, "bldgclass": "C1", "borough": 1, "numfloors": 2,
                                      "residential_units": 1}).json()
    assert r["confidence_low"] < r["predicted_price"] < r["confidence_high"]
    assert off["1|C"] < 0          # Manhattan walk-ups were over-predicted on unseen 2026 sales


@pytest.mark.parametrize("cls,flagged", [("D4", True), ("R4", True), ("C6", True), ("A1", False), ("C1", False), ("D1", False)])
def test_apartment_units_use_building_comparables(client, cls, flagged):
    r = client.post("/predict", json={"latitude": 40.7589, "longitude": -73.9851, "gross_square_feet": 950,
                                      "building_age": 40, "bldgclass": cls, "borough": 1, "numfloors": 10,
                                      "residential_units": 1}).json()
    unit_codes = {"UNIT_COMPS_BUILDING", "UNIT_COMPS_BUILDING_SIZED", "UNIT_COMPS_AREA"}
    assert bool(unit_codes & set(r["valuation_warnings"] + r["valuation_notes"])) is flagged
    assert bool(unit_codes & set(r["avm_qc"]["qc_flags"])) is flagged
    assert (r["valuation_method"] == "building_comparables") is flagged
    assert r["market_calibration"] > 0
    if flagged:
        u = r["unit_comparables"]
        assert r["confidence_low"] < r["predicted_price"] < r["confidence_high"]
        assert 100_000 < r["predicted_price"] < 10_000_000
        assert r["top_drivers"] == []
        assert u["evidence"] in ("b3", "b1", "near", "area")


def test_unit_comps_prefer_the_building(client):
    """A Manhattan co-op building with many recorded unit sales is matched by location."""
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).resolve().parent.parent / "data/processed/nyc_unit_comps.json").read_text())
    k, lat, lon, fam, bor, nta, n, m, addr, *_ = max((b for b in doc["buildings"] if b[3] == "coop" and b[4] == 1),
                                                 key=lambda b: b[6])
    r = client.post("/predict", json={"latitude": lat, "longitude": lon, "gross_square_feet": 900, "building_age": 50,
                                      "bldgclass": "D4", "borough": 1, "numfloors": 12, "residential_units": 1}).json()
    assert r["unit_comparables"]["building_sales"] == n and r["unit_comparables"]["building_address"] == addr
    assert "UNIT_COMPS_BUILDING" in r["valuation_notes"] and r["valuation_warnings"] == []


def test_unified_passes_warnings(client):
    r = client.post("/api/nyc/predict", json={"latitude": 40.7589, "longitude": -73.9851, "property_type": "D4",
                                              "region": "1", "values": {"area": 950, "age": 40, "floors": 10,
                                                                        "units": 1}}).json()
    assert r.get("warnings") and r["warnings"][0].startswith("UNIT_COMPS"), r
    assert r.get("interval_level") == 0.8


def test_condo_unit_size_used(client):
    """Condo in a building with a known median unit: a bigger entered area prices higher, by the
    fitted elasticity, and the warning says the area was used. Co-ops ignore the area."""
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).resolve().parent.parent / "data/processed/nyc_unit_comps.json").read_text())
    b = max((b for b in doc["buildings"] if b[3] == "condo" and b[4] == 1 and b[9]), key=lambda b: b[6])
    body = {"latitude": b[1], "longitude": b[2], "building_age": 20, "bldgclass": "R4", "borough": 1,
            "numfloors": 20, "residential_units": 1}
    small = client.post("/predict", json={**body, "gross_square_feet": b[9]}).json()
    big = client.post("/predict", json={**body, "gross_square_feet": b[9] * 2}).json()
    ratio = big["predicted_price"] / small["predicted_price"]
    assert abs(ratio - 2 ** doc["condo_size"]["slope"]) < 0.01
    assert small["valuation_notes"] == ["UNIT_COMPS_BUILDING_SIZED"] and small["valuation_warnings"] == []
    coop = {**body, "bldgclass": "D4"}
    a = client.post("/predict", json={**coop, "gross_square_feet": 500}).json()["predicted_price"]
    c = client.post("/predict", json={**coop, "gross_square_feet": 2000}).json()["predicted_price"]
    assert a == c


def test_sized_condo_shows_price_per_area(client):
    """Price per sq ft is shown when the area was used (sized condo), hidden for co-ops (area ignored)."""
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).resolve().parent.parent / "data/processed/nyc_unit_comps.json").read_text())
    b = max((b for b in doc["buildings"] if b[3] == "condo" and b[4] == 1 and b[9]), key=lambda b: b[6])
    body = {"latitude": b[1], "longitude": b[2], "gross_square_feet": 800, "building_age": 20, "borough": 1,
            "numfloors": 20, "residential_units": 1}
    condo = client.post("/predict", json={**body, "bldgclass": "R4"}).json()
    assert condo["price_per_sqft"] == round(condo["predicted_price"] / 800)
    assert client.post("/predict", json={**body, "bldgclass": "D4"}).json()["price_per_sqft"] is None
    u = client.post("/api/nyc/predict", json={"latitude": b[1], "longitude": b[2], "property_type": "R1", "region": "1",
                                              "values": {"area": 800, "age": 20, "floors": 20, "units": 1}}).json()
    assert u["price_per_unit"] is not None or u["notes"] != ["UNIT_COMPS_BUILDING_SIZED"]


def test_building_priced_apartment_is_a_note_not_a_warning(client):
    """Same-building pricing is information (notes): no warning, so the UI takes confidence from the
    calibrated range. No sale in the building stays a warning (UI: low confidence)."""
    import json
    from pathlib import Path
    doc = json.loads((Path(__file__).resolve().parent.parent / "data/processed/nyc_unit_comps.json").read_text())
    b = max((b for b in doc["buildings"] if b[3] == "coop" and b[4] == 1), key=lambda b: b[6])
    u = client.post("/api/nyc/predict", json={"latitude": b[1], "longitude": b[2], "property_type": "D4", "region": "1",
                                              "values": {"area": 900, "age": 50, "floors": 12, "units": 1}}).json()
    assert u["warnings"] == [] and u["notes"] == ["UNIT_COMPS_BUILDING"] and u["interval_level"]
    far = client.post("/api/nyc/predict", json={"latitude": 40.7589, "longitude": -73.9851, "property_type": "D4",
                                                "region": "1", "values": {"area": 900, "age": 40, "floors": 10, "units": 1}}).json()
    assert far["warnings"] == ["UNIT_COMPS_AREA"]
