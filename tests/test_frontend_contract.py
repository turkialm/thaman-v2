"""Frontend contract tests (spec v2 §4.3 / §9).

1. i18n/en.json and i18n/ar.json have identical key sets.
2. Every feature name the API returns (SHAP drivers and nearby/spatial fields)
   has an entry in frontend/shared/features.js.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
I18N = ROOT / "frontend" / "shared" / "i18n"
FEATURES_JS = ROOT / "frontend" / "shared" / "features.js"


def _keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out |= _keys(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}"}
    return out


def test_i18n_key_parity():
    en = _keys(json.loads((I18N / "en.json").read_text(encoding="utf-8")))
    ar = _keys(json.loads((I18N / "ar.json").read_text(encoding="utf-8")))
    assert en - ar == set(), f"keys only in en.json: {sorted(en - ar)}"
    assert ar - en == set(), f"keys only in ar.json: {sorted(ar - en)}"


def _feature_entries() -> set:
    src = FEATURES_JS.read_text(encoding="utf-8")
    return set(re.findall(r"^\s*([a-z0-9_]+)\s*:\s*F\(", src, re.M))


# Inputs span property types and neighbourhoods so many different drivers appear.
_NYC = [
    {"latitude": 40.6892, "longitude": -73.9442, "gross_square_feet": 1800, "building_age": 55, "bldgclass": "A1", "borough": 3, "numfloors": 2, "residential_units": 1},
    {"latitude": 40.7589, "longitude": -73.9851, "gross_square_feet": 950, "building_age": 40, "bldgclass": "D4", "borough": 1, "numfloors": 12, "residential_units": 1},
    {"latitude": 40.7282, "longitude": -73.7949, "gross_square_feet": 2400, "building_age": 30, "bldgclass": "C0", "borough": 4, "numfloors": 3, "residential_units": 3},
    {"latitude": 40.5795, "longitude": -74.1502, "gross_square_feet": 1600, "building_age": 85, "bldgclass": "A2", "borough": 5, "numfloors": 2, "residential_units": 1},
]
_RYD = [
    {"latitude": 24.7136, "longitude": 46.6753, "property_type": "فيلا", "area_sqm": 300},
    {"latitude": 24.6877, "longitude": 46.7219, "property_type": "شقة", "area_sqm": 150},
    {"latitude": 24.7743, "longitude": 46.7382, "property_type": "قطعة أرض-سكنى", "area_sqm": 600},
    {"latitude": 24.6000, "longitude": 46.7500, "property_type": "عمارة", "area_sqm": 800},
]


@pytest.fixture(scope="module")
def returned_features(client):
    names = set()
    for path, bodies in (("/predict", _NYC), ("/predict/riyadh", _RYD)):
        for body in bodies:
            r = client.post(path, json=body)
            assert r.status_code == 200, r.text
            d = r.json()
            names |= {x["feature"] for x in d.get("top_drivers", [])}
            names |= set(d.get("spatial_features", {}))
    return names


def test_every_returned_feature_has_a_label(returned_features):
    missing = returned_features - _feature_entries()
    assert not missing, f"features.js has no entry for: {sorted(missing)}"
