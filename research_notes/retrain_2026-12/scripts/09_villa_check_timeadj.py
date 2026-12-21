"""
09_villa_check_timeadj.py: REGA villa check (research_notes/nosuhail_2026-12/villa_check.py) for v17 and the
timeadj candidates. REGA Riyadh villa sales indicators 2025 (district SAR/m2 = value / area, >= 5 deeds) vs a
villa estimate at the district point today (lag map from the v17 cell table through 2026 Q4).
timeadj candidates get the time-adjusted features for quarter 20271 (values from quarters <= 2026 Q4); cand_dir
ending in ":stale3" also swaps the lag for the time-adjusted price where the villa cell is >= 3 quarters old.
Caveat (as for v17): REGA 2025 villa indicators are also the villas' price evidence, so this check is easier than
real deeds.

  TIMEADJ_CSV=work/timeadj_features.csv python 09_villa_check_timeadj.py name=cand_dir[:stale3] ...
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "research_notes/nosuhail_2026-12"))
from score_pit import PL, lag_map_from_df  # noqa: E402

sys.path.insert(0, str(HERE))
from common import norm  # noqa: E402

NEWD = WT / "data/new_data_2026-12-09/riyadh"
DF_PKL = Path(os.environ.get("DF_PKL", WT / "models/candidates/ns_NSb_s42/df.pkl"))   # cell table (v17 default; v18 run: DF_PKL=ta18_A_s42)
TA_COLS = ["ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
Q_NOW = 20271
qi = lambda q: (int(q) // 10) * 4 + int(q) % 10  # noqa: E731


def main():
    from fastapi.testclient import TestClient
    from shapely.geometry import shape

    import api.main as M
    from api.riyadh_market import norm_district
    gj = json.loads((WT / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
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
    ta = pd.read_csv(os.environ["TIMEADJ_CSV"], encoding="utf-8-sig").drop_duplicates(["district_key", "ptype", "quarter_id"])
    TA = dict(zip(zip(ta.district_key, ta.ptype, ta.quarter_id), ta[TA_COLS].to_dict("records")))
    DF = pd.read_pickle(DF_PKL)
    lm, fb, _ = lag_map_from_df(DF, 20264, min_quarter=20241)
    lk, c1, c2 = PL.build(DF[["district_ar", "quarter_id", PL.TARGET]], 20264)

    class _NoShap:
        def explain_row(self, x):
            return np.zeros(x.shape[1]), 0.0
    ctx = {}
    with TestClient(M.app) as c:
        S, sp = M._scorer, M._riyadh_spatial
        live_stack, live_meta = S._riyadh_stack, S._riyadh_meta
        orig = type(S).predict_riyadh

        def wrapped(self, **kw):
            if "ta_stale" in self._riyadh_meta["feature_names"]:
                v = TA.get((norm(ctx["district"]), "villa", Q_NOW))
                for col in TA_COLS:
                    x = None if v is None else v[col]
                    kw[col] = 0.0 if x is None or not np.isfinite(x) else float(x)
                tp = kw["ta_timeadj_psqm"]
                kw["log_ta_timeadj_psqm"] = float(np.log(tp)) if tp > 0 else 0.0
                if ctx["stale3"] and tp > 0:
                    e = self._riyadh_meta["district_type_lag_map"].get(f"{ctx['district']}|villa")
                    if not e or not e.get("quarter") or qi(Q_NOW) - qi(e["quarter"]) >= 3:
                        kw["district_type_lag1q_psqm"] = tp
            return orig(self, **kw)
        S.predict_riyadh = wrapped.__get__(S)
        try:
            for name, src in (x.split("=", 1) for x in sys.argv[1:]):
                ctx["stale3"] = src.endswith(":stale3")
                src = src.removesuffix(":stale3")
                stack = joblib.load(WT / src / "riyadh_stack.pkl")
                meta = {**live_meta, **json.loads((WT / src / "riyadh_meta.json").read_text(encoding="utf-8"))}
                meta["district_type_lag_map"], meta["city_type_lag_fallback"] = lm, fb
                S._riyadh_stack = {**stack, "district_lag_map": lk, "city_lag1_median": c1, "city_lag2_median": c2}
                S._riyadh_meta, S._riyadh_shap_explainer = meta, _NoShap()
                M._ratio_cache.clear()
                rows = []
                for r in a.itertuples():
                    p = pts[r.d]
                    ctx["district"] = sp._district_names[sp.district_index(p.y, p.x)]
                    j = c.post("/predict/riyadh", json={"latitude": p.y, "longitude": p.x, "property_type": "فيلا",
                                                        "area_sqm": float(np.clip(r.area / r.n, 250, 1200))}).json()
                    rows.append(dict(actual=r.actual, pred=j.get("predicted_price_sqm")))
                A = pd.DataFrame(rows).dropna()
                lr = np.log(A.pred / A.actual)
                print(f"{name:10} n={len(A)} pred/actual {np.exp(lr.median()):.2f} "
                      f"MedAPE {np.median(np.abs(A.pred / A.actual - 1)) * 100:.2f}", flush=True)
        finally:
            S._riyadh_stack, S._riyadh_meta = live_stack, live_meta
            S.predict_riyadh = orig.__get__(S)


if __name__ == "__main__":
    main()
