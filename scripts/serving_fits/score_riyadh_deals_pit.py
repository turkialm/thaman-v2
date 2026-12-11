"""
Point-in-time scores of the Riyadh deals (ledger L-19).

    python scripts/serving_fits/score_riyadh_deals_pit.py

The deal scores the serving fits were judged on come from today's API, whose district×type lag map (the #1
feature: last quarter's district median) is as of the newest quarter, so a deal from 2026 Q2 was priced
with medians of 2026 Q2-Q4, which include the deal itself. Here every deal is re-scored with the lag map
rebuilt from quarters strictly before its own (refresh_riyadh_serving_lags.build(asof=previous quarter)),
v12-era cells (no quarter) kept, size adjustment off (raw model). Deals = the current sample in
riyadh_deals_serving_preds.csv (redrawn by fit_conformal_riyadh.py at every refresh); pred_psqm =
point-in-time raw score. Used by scripts/monitoring/{backtest,scoreboard,drift_report}.py; run by
quarterly_refresh_riyadh.py after the ranges step. ~2 min.

Output: data/processed/riyadh_deals_pit_preds_raw.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
DEALS = ROOT / "data/processed/riyadh_deals_serving_preds.csv"
OUT = ROOT / "data/processed/riyadh_deals_pit_preds_raw.csv"
POLYS = ROOT / "data/processed/riyadh_district_polygons.geojson"


def prev_quarter(q: int) -> int:
    return q - 1 if q % 10 > 1 else (q // 10 - 1) * 10 + 4


def main():
    from fastapi.testclient import TestClient
    from shapely.geometry import shape

    import api.main as M
    import refresh_riyadh_serving_lags as L
    from api.riyadh_market import norm_district

    deals = pd.read_csv(DEALS, parse_dates=["date"])[["date", "district_ar", "ptype", "area", "psqm"]]
    cent = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point()
            for f in json.loads(POLYS.read_text(encoding="utf-8"))["features"]}
    deals["q"] = deals.date.dt.year * 10 + deals.date.dt.quarter
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        M._scorer._riyadh_shap_explainer = _NoShap()
        meta = M._scorer._riyadh_meta
        cur, cur_fb = dict(meta["district_type_lag_map"]), dict(meta["city_type_lag_fallback"])
        M._riyadh_size_log("apartment", 100.0)
        par, M._RIYADH_SIZE["par"] = M._RIYADH_SIZE["par"], {}          # raw model: no size adjustment

        def post(r):
            pt = cent[norm_district(r.district_ar)]
            return c.post("/predict/riyadh", json={"latitude": pt.y, "longitude": pt.x, "property_type": r.ptype,
                                                   "area_sqm": float(r.area)}).json().get("predicted_price_sqm")
        out = []
        try:
            for q, g in deals.groupby("q"):
                lm, fb, last = L.build(asof=prev_quarter(q))
                assert last < q, "lag map must end before the deals' quarter"
                meta["district_type_lag_map"] = {**{k: v for k, v in cur.items() if v.get("quarter") is None}, **lm}
                meta["city_type_lag_fallback"] = fb
                g = g.copy()
                g["pred_psqm"] = [post(r) for r in g.itertuples()]
                out.append(g)
                print(f"  {q}: {len(g)} deals, lags as of {last}")
        finally:
            meta["district_type_lag_map"], meta["city_type_lag_fallback"], M._RIYADH_SIZE["par"] = cur, cur_fb, par
    res = pd.concat(out).drop(columns="q").dropna(subset=["pred_psqm"])
    res["pred_psqm"] = res.pred_psqm.round().astype(int)
    res.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(res)} deals)")


if __name__ == "__main__":
    main()
