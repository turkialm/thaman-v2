"""Point-in-time scoring of Riyadh stacks on MOJ open deeds, with no Suhail input for the candidates.

Copy of the data plan's gate2_score.py, reduced:
  * deed types: MOJ has none since 2025, so the harness's area rule (< 250 m2 = apartment, else plot_or_villa);
    the Suhail-linked type labels (gate2_types.py) are not used;
  * serving lag map (district_type_lag_map) for a candidate: built from the run's own cell table (df.pkl, REGA +
    MOJ cells), quarters <= the quarter before the deed; the live model keeps its served map (its own inputs);
  * the stack's district lag lookup rebuilt the same way (pit_lookup.build on the run's df.pkl);
  * no size adjustment for candidates (the served table was fitted on Suhail deals); the live model is also
    reported with it, as served.
  python score_pit.py MOJ_DIR OUT.csv name=live|candidate_dir=df.pkl ...
Runs the app from the thaman-app checkout in memory; writes nothing there.
"""
import copy
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO = Path.home() / "Desktop/THAMAN/thaman-app"
WT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "serving_fits"))
sys.path.insert(0, str(Path.home() / "Desktop/THAMAN/thaman-dataplan-wt/research_notes/data_plan_2026-12/scripts"))
import pit_lookup as PL  # noqa: E402

PTYPE = {"apartment": "apartment", "plot_or_villa": "residential_plot"}
KEY = {"apartment": "apt", "residential_plot": "plot"}
TYPES = [("is_apartment", "apt"), ("is_villa", "villa"), ("is_residential_plot", "plot"), ("is_building", "bldg")]


def prev_quarter(q):
    return q - 1 if q % 10 > 1 else (q // 10 - 1) * 10 + 4


def lag_map_from_df(h, asof, min_quarter=20251):
    """refresh_riyadh_serving_lags.build, on a run's own cell table instead of the Suhail-relabelled medians."""
    h = h.assign(t=np.select([h[c] == 1 for c, _ in TYPES], [t for _, t in TYPES], "other"))
    h = h[(h.t != "other") & (h.quarter_id >= min_quarter) & (h.quarter_id <= asof)]
    q = (h.groupby(["district_ar", "t", "quarter_id"]).sale_price_sar_sqm.agg(["median", "std"]).reset_index()
         .sort_values("quarter_id"))
    gstd = float(q["std"].median()) if q["std"].notna().any() else float(h.sale_price_sar_sqm.std())
    lm = {}
    for (d, t), g in q.groupby(["district_ar", "t"]):
        s1 = g["std"].iloc[-1]
        lm[f"{d}|{t}"] = {"lag1": round(float(g["median"].iloc[-1]), 1),
                          "lag2": round(float(g["median"].iloc[-2] if len(g) >= 2 else g["median"].iloc[-1]), 1),
                          "std1": round(float(s1) if pd.notna(s1) else gstd, 1), "quarter": int(g.quarter_id.iloc[-1])}
    last = int(q.quarter_id.max())
    fb = {t: {"lag1": round(float(g["median"].median()), 1), "std1": round(gstd, 1)}
          for t, g in q[q.quarter_id == last].groupby("t")}
    return lm, fb, last


def main():
    moj, out_csv = Path(sys.argv[1]), Path(sys.argv[2])
    models = [a.split("=", 2) for a in sys.argv[3:]]
    from fastapi.testclient import TestClient

    import api.main as M
    import fit_riyadh_size_adjustment as A
    import refresh_riyadh_serving_lags as L

    d = pd.read_csv(moj / "moj_clean.csv", parse_dates=["date"], encoding="utf-8-sig")
    ok = pd.read_csv(moj / "results.csv", encoding="utf-8-sig")[["deal_ref", "district_ok"]]
    d = d.merge(ok, on="deal_ref", how="inner", validate="1:1")
    d = d[d.district_ok].reset_index(drop=True)
    d["ptype"] = d.type.map(PTYPE)
    res = d[["deal_ref", "date", "q", "district_ar", "type", "ptype", "area_sqm", "psqm"]].copy()
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        S = M._scorer
        sp = M._riyadh_spatial
        res["api_district"] = [sp._district_names[sp.district_index(r.lat, r.lon)] for r in d.itertuples()]
        live_stack, live_meta = S._riyadh_stack, S._riyadh_meta
        cur, cur_fb = dict(live_meta["district_type_lag_map"]), dict(live_meta["city_type_lag_fallback"])
        M._riyadh_size_log("apartment", 100.0)
        par, M._RIYADH_SIZE["par"] = M._RIYADH_SIZE["par"], {}
        try:
            for name, src, dfp in models:
                DF = pd.read_pickle(dfp)
                if src == "live":
                    stack, meta = live_stack, live_meta
                else:
                    stack = joblib.load(WT / src / "riyadh_stack.pkl")
                    meta = json.loads((WT / src / "riyadh_meta.json").read_text(encoding="utf-8"))
                meta = copy.deepcopy(meta)
                S._riyadh_stack, S._riyadh_meta, S._riyadh_shap_explainer = stack, meta, _NoShap()
                preds = np.full(len(d), np.nan)
                for q, g in d.groupby("q"):
                    asof = prev_quarter(q)
                    if src == "live":
                        lm, fb, last = L.build(asof=asof)
                        meta["district_type_lag_map"] = {**{k: v for k, v in cur.items() if v.get("quarter") is None}, **lm}
                    else:
                        lm, fb, last = lag_map_from_df(DF, asof)
                        meta["district_type_lag_map"] = lm
                    assert last < q
                    meta["city_type_lag_fallback"] = fb
                    lk, c1, c2 = PL.build(DF[["district_ar", "quarter_id", PL.TARGET]], asof)
                    S._riyadh_stack = {**stack, "district_lag_map": lk, "city_lag1_median": c1, "city_lag2_median": c2}
                    if hasattr(M, "_ratio_cache"):
                        M._ratio_cache.clear()
                    for i, r in zip(g.index, g.itertuples()):
                        j = c.post("/predict/riyadh", json={"latitude": r.lat, "longitude": r.lon, "property_type": r.ptype,
                                                            "area_sqm": float(r.area_sqm)}).json()
                        preds[i] = j.get("predicted_price_sqm")
                    print(f"  {name} {q}: {len(g)}", flush=True)
                res[f"raw_{name}"] = preds
                if src == "live":
                    size = json.loads((REPO / "data/processed/riyadh_size_adjustment.json").read_text(encoding="utf-8"))["types"]
                    res[f"served_{name}"] = A.apply(res.assign(pred_psqm=preds, area=res.area_sqm), size)
        finally:
            S._riyadh_stack, S._riyadh_meta = live_stack, live_meta
            live_meta["district_type_lag_map"], live_meta["city_type_lag_fallback"] = cur, cur_fb
            M._RIYADH_SIZE["par"] = par
    res.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("wrote", out_csv, len(res))


if __name__ == "__main__":
    main()
