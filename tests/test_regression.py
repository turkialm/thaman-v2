"""
THAMAN — Regression Tests
==========================
Pin current model outputs. Any change in model weights, feature engineering,
or preprocessing that shifts these outputs by >5% fails the test, forcing
an explicit acknowledgement of the regression.

Update pins after intentional model retrain:
    python tests/update_regression_pins.py
Run with:  pytest tests/test_regression.py -v
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app

# ── Pinned baselines (re-pinned 2026-07-10 after district_ar metro-lookup fix) ──────
# NYC — raw scorer via API /predict endpoint
_NYC_PINS = [
    {
        "desc": "Brooklyn A1 single-family (1800 sqft, age 55)",
        "req": {
            "latitude": 40.6892, "longitude": -73.9442,
            "gross_square_feet": 1800, "building_age": 55,
            "bldgclass": "A1", "borough": 3,
            "numfloors": 2, "residential_units": 1,
        },
        "expected_price":  1_757_785,  # re-pinned 2026-12-09: serving-skew fix + market calibration (was 1,420,444; comps IQR $1.17M–$1.83M)
        "tolerance_pct":   5.0,
    },
    {
        "desc": "Manhattan D4 elevator condo (950 sqft, age 40)",
        "req": {
            "latitude": 40.7589, "longitude": -73.9851,
            "gross_square_feet": 950, "building_age": 40,
            "bldgclass": "D4", "borough": 1,
            "numfloors": 12, "residential_units": 1,
        },
        "expected_price":    367_141,  # 2026-12-09: co-op unit priced from comparables (model gave 2,247,486 = building-scale); 397,321 before the condo/2025 sales repair
        "tolerance_pct":   5.0,
    },
    {
        "desc": "Queens B2 two-family (2400 sqft, age 60)",
        "req": {
            "latitude": 40.7282, "longitude": -73.7949,
            "gross_square_feet": 2400, "building_age": 60,
            "bldgclass": "B2", "borough": 4,
            "numfloors": 2, "residential_units": 2,
        },
        "expected_price":  1_361_134,  # re-pinned 2026-12-09: serving-skew fix (was 1,212,363; comps median $1.67M)
        "tolerance_pct":   5.0,
    },
]

# Riyadh — via /predict/riyadh endpoint
_RYD_PINS = [
    {
        "desc": "Al-Wurud villa 300m²",
        "req":  {"latitude": 24.7136, "longitude": 46.6753, "property_type": "villa",     "area_sqm": 300},
        "expected_psqm":  9075,          # re-pinned 2026-12-18: Riyadh v18 (REI and district x type encoding served as in training; REGA 2025 Al-Wurud villas 13,299 SAR/m2; v17 gave 7,388). Was 7680, re-pinned 2026-12-13 (approved): scraper reached all districts (L-33), Al-Wurud villa lag 2025 Q2 6,941 -> 2026 Q1 10,033. Was 6842 (v13)
        "expected_total": 2_722_500,
        "tolerance_pct":  5.0,
    },
    {
        "desc": "Al-Dubbat apartment 150m²",
        "req":  {"latitude": 24.6877, "longitude": 46.7219, "property_type": "apartment", "area_sqm": 150},
        "expected_psqm":  7079,          # re-pinned 2026-12-18: Riyadh v18 (typed district encoding; Al-Dubbat apt lag 6,820). v17: 5973, re-pinned 2026-12-18: Riyadh v17 (open data only, no Suhail; Al-Dubbat apt lag 2025 Q2 6,820, stale). Was 5545. 2026-12-09: Riyadh v14 (4500 on v13 after skew fix; MOJ 2025 district median 6,519)
        "expected_total": 1_061_850,
        "tolerance_pct":  5.0,
    },
    {
        "desc": "Northern Riyadh plot 600m²",
        "req":  {"latitude": 24.7743, "longitude": 46.7382, "property_type": "plot",      "area_sqm": 600},
        "expected_psqm":  4943,          # re-pinned 2026-12-18: Riyadh v18 (plots no longer get the all-type district encoding; REGA 2025 Al-Hamra plots 7,031 SAR/m2). v17: 4391, re-pinned 2026-12-18: Riyadh v17 (no Suhail: Al-Hamra plot lag back to REGA 2024 Q4 5,168, stale; size adjustment refit on MOJ deeds, 600 m2 plot -12%). Was 5216. 2026-12-17: Riyadh v15 (no for-sale listing features; v14 gave 4914). 2026-12-13 (approved): L-33, Al-Hamra plot lag pre-2025 5,168 -> 2026 Q4 8,000 (4 deeds). Was 3913. 2026-12-09: + size adjustment (600 m² plot −19%; held-out 450–800 m² plots 0.85→0.99× actual). v14 alone 4831
        "expected_total": 2_965_800,
        "tolerance_pct":  5.0,
    },
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _within_pct(actual: float, expected: float, pct: float) -> bool:
    if expected == 0:
        return actual == 0
    return abs(actual - expected) / expected * 100 <= pct


@pytest.mark.parametrize("pin", _NYC_PINS, ids=[p["desc"] for p in _NYC_PINS])
def test_nyc_regression(client, pin):
    resp = client.post("/predict", json=pin["req"])
    assert resp.status_code == 200, resp.text
    actual = resp.json()["predicted_price"]
    assert _within_pct(actual, pin["expected_price"], pin["tolerance_pct"]), (
        f"{pin['desc']}: got ${actual:,.0f}, expected ${pin['expected_price']:,.0f} "
        f"(±{pin['tolerance_pct']}%)"
    )


@pytest.mark.parametrize("pin", _RYD_PINS, ids=[p["desc"] for p in _RYD_PINS])
def test_riyadh_regression(client, pin):
    resp = client.post("/predict/riyadh", json=pin["req"])
    assert resp.status_code == 200, resp.text
    data = resp.json()
    actual_psqm  = data["predicted_price_sqm"]
    actual_total = data["predicted_total_sar"]
    assert _within_pct(actual_psqm, pin["expected_psqm"], pin["tolerance_pct"]), (
        f"{pin['desc']}: psqm got {actual_psqm}, expected {pin['expected_psqm']} "
        f"(±{pin['tolerance_pct']}%)"
    )
    assert _within_pct(actual_total, pin["expected_total"], pin["tolerance_pct"]), (
        f"{pin['desc']}: total got {actual_total:,.0f}, expected {pin['expected_total']:,.0f} "
        f"(±{pin['tolerance_pct']}%)"
    )
