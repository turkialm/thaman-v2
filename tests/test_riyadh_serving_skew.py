"""Train/serve skew guards for Riyadh: every model feature must be supplied at serving, and the
serving lag lookups must be current. (The district×type lag map was once v12-era: serving ran 15-20% below the model's offline predictions.)"""
import json
from pathlib import Path

import pytest

import api.main as M

ROOT = Path(__file__).resolve().parent.parent
# Features knowingly not supplied at serving (none since v17 dropped log_suhail_n_trans with the Suhail data).
INTENTIONAL: set = set()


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


def test_riyadh_hybrid_plots_model(client):
    """Hybrid (2026-12-21): residential plots are priced by the plots model (v18 + time-adjusted district price),
    every other type by the v18 stack. The plots model reads the time-adjusted row of the quarter after the lag map's
    latest cell quarter (the point-in-time pairing it was scored on), never a later, extrapolated quarter."""
    import json as _json
    from pathlib import Path as _P

    import api.main as M
    S = M._scorer
    if S._riyadh_stack_plots is None:
        pytest.skip("no plots model (models/riyadh_stack_plots.pkl)")
    pm = S._riyadh_meta["plots_model"]
    assert len(pm["feature_names"]) == len(S._riyadh_meta["feature_names"]) + 7
    base = {f: 0.0 for f in pm["feature_names"]}
    assert S.predict_riyadh(**{**base, "is_residential_plot": 1})["submodel"] == pm["version"]
    assert S.predict_riyadh(**{**base, "is_apartment": 1})["submodel"] is None
    lag_map = S._riyadh_meta["district_type_lag_map"]
    latest = max(v.get("quarter") or 0 for v in lag_map.values())
    nxt = latest + 1 if latest % 10 < 4 else (latest // 10 + 1) * 10 + 1
    doc = _json.loads((_P(__file__).resolve().parents[1] / "data/processed/riyadh_timeadj_plots.json").read_text(encoding="utf-8"))
    key, row = next(iter(doc["quarters"][str(nxt)].items()))
    district = next(k.split("|")[0] for k in lag_map if M._ta_key(k.split("|")[0]) == key)
    got = M._riyadh_timeadj_plot(district, lag_map)
    assert [got[c] for c in doc["columns"]] == [0.0 if v is None else v for v in row]
    assert M._riyadh_timeadj_plot("no such district", lag_map)["ta_timeadj_psqm"] == 0.0
