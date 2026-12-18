"""REGA villa check (data plan villa_check.py part A/C) with no Suhail input for candidates.
REGA Riyadh villa sales indicators 2025 (district SAR/m2 = value / area, >= 5 deeds) vs a villa estimate at the
district point today. Candidates: lag map from their own cell table (latest quarters); live: its served map.
  python villa_check.py name=live|candidate_dir=df.pkl ...
"""
import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_pit import PL, REPO, WT, lag_map_from_df  # noqa: E402

NEWD = WT / "data/new_data_2026-12-09/riyadh"


def main():
    from shapely.geometry import shape
    from fastapi.testclient import TestClient
    import api.main as M
    from api.riyadh_market import norm_district
    gj = json.loads((REPO / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
    pts = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point() for f in gj["features"]}
    reg = []
    for f in sorted((NEWD / "rega_riyadh").glob("Sales_transaction_indicators_in_Riyadh_*2025.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        cols = list(d.columns)
        d = d.rename(columns={cols[4]: "city", cols[5]: "district", cols[6]: "ptype", cols[8]: "n", cols[9]: "value", cols[10]: "area"})
        reg.append(d[(d.city == "الرياض") & (d.ptype == "فيلا")][["district", "n", "value", "area"]])
    reg = pd.concat(reg)
    for c in ("n", "value", "area"):
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    a = reg.groupby("district").sum().reset_index()
    a["d"] = a.district.map(norm_district)
    a = a[a.d.isin(pts) & (a.n >= 5)]
    a["actual"] = a.value / a.area

    class _NoShap:
        def explain_row(self, x):
            return np.zeros(x.shape[1]), 0.0
    with TestClient(M.app) as c:
        S = M._scorer
        live_stack, live_meta = S._riyadh_stack, S._riyadh_meta
        try:
            for name, src, dfp in (x.split("=", 2) for x in sys.argv[1:]):
                if src == "live":
                    stack, meta = live_stack, copy.deepcopy(live_meta)
                else:
                    stack = joblib.load(WT / src / "riyadh_stack.pkl")
                    meta = json.loads((WT / src / "riyadh_meta.json").read_text(encoding="utf-8"))
                    DF = pd.read_pickle(dfp)
                    lm, fb, _ = lag_map_from_df(DF, 20264, min_quarter=20241)
                    meta["district_type_lag_map"], meta["city_type_lag_fallback"] = lm, fb
                    lk, c1, c2 = PL.build(DF[["district_ar", "quarter_id", PL.TARGET]], 20264)
                    stack = {**stack, "district_lag_map": lk, "city_lag1_median": c1, "city_lag2_median": c2}
                S._riyadh_stack, S._riyadh_meta, S._riyadh_shap_explainer = stack, meta, _NoShap()
                if hasattr(M, "_ratio_cache"):
                    M._ratio_cache.clear()
                rows = []
                for r in a.itertuples():
                    p = pts[r.d]
                    j = c.post("/predict/riyadh", json={"latitude": p.y, "longitude": p.x, "property_type": "فيلا",
                                                        "area_sqm": float(np.clip(r.area / r.n, 250, 1200))}).json()
                    rows.append(dict(actual=r.actual, pred=j.get("predicted_price_sqm"), n=r.n, w=r.area))
                A = pd.DataFrame(rows).dropna()
                A["ratio"] = A.pred / A.actual
                lr = np.log(A.ratio)
                print(f"{name:10} n={len(A)} pred/actual {np.exp(lr.median()):.2f} MedAPE {np.median(np.abs(A.ratio - 1)) * 100:.1f} "
                      f"within25 {np.mean(np.abs(lr) < np.log(1.25)):.0%}", flush=True)
        finally:
            S._riyadh_stack, S._riyadh_meta = live_stack, live_meta


if __name__ == "__main__":
    main()
