"""Train/serve skew guards for Riyadh: every model feature must be supplied at serving, and the
serving lag lookups must be current. (Bayut district features were silently 0 and the
district×type lag map was v12-era: serving ran 15-20% below the model's offline predictions.)"""
import json
from pathlib import Path

import pytest

import api.main as M

ROOT = Path(__file__).resolve().parent.parent
# Constant in training too, so 0 at serving matches what the model learned.
INTENTIONAL = {"log_suhail_n_trans",       # Suhail starts Jun 2025, training rows end 2024 → always 0
               "haraj_plot_age_yr"}        # all-NaN in training → trees never split on it


@pytest.fixture(scope="module")
def served(client):
    sc = M._scorer
    seen, orig = [], sc.predict_riyadh
    sc.predict_riyadh = lambda **kw: (seen.append(kw), orig(**kw))[1]
    try:
        for lat, lon in ((24.8370, 46.6600), (24.6300, 46.7100), (24.7740, 46.7380)):
            for t in ("residential_plot", "apartment", "villa", "building"):
                assert client.post("/predict/riyadh", json={"latitude": lat, "longitude": lon,
                                                             "property_type": t, "area_sqm": 300}).status_code == 200
    finally:
        sc.predict_riyadh = orig
    return sc._riyadh_meta["feature_names"], seen


def test_every_feature_is_supplied(served):
    names, rows = served
    missing = {f for f in names if all(f not in r for r in rows)} - INTENTIONAL
    assert not missing, f"features never supplied at serving (silently 0): {sorted(missing)}"


def test_bayut_district_features_are_real(served):
    _, rows = served
    assert all(r.get("bayut_median_psqm", 0) > 0 for r in rows)


def test_district_resolved_by_polygon(client):
    # point inside النرجس; its nearest district *centroid* is العارض's
    r = client.post("/predict/riyadh", json={"latitude": 24.8370, "longitude": 46.6600,
                                              "property_type": "villa", "area_sqm": 300}).json()
    assert r["district_ar"].replace("حي ", "") == "النرجس"


def test_serving_lags_are_from_the_latest_holdout_quarter():
    meta = json.loads((ROOT / "models/riyadh_meta.json").read_text(encoding="utf-8"))
    import pandas as pd
    latest = int(pd.read_csv(ROOT / "data/processed/riyadh_district_type_quarter_medians.csv", encoding="utf-8-sig").quarter_id.max())
    assert meta.get("serving_lags_asof_quarter") == latest, "run scripts/serving_fits/refresh_riyadh_serving_lags.py"
