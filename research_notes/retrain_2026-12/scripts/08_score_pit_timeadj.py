"""
08_score_pit_timeadj.py: point-in-time scores of the MOJ open deeds for a timeadj candidate, through the app.

Same loop as scripts/serving_fits/score_riyadh_deals_pit.py (lag map and the stack's district lag lookup rebuilt
from quarters before each deed's quarter, size adjustment and apartment method off = raw model), plus the
time-adjusted features injected into the scorer from the leak-checked table (04 + 07): district key x ptype x
the deed's quarter, values from earlier quarters only. Missing -> 0.0, as the trainer's fillna(0).
STALE3=1 (config b): the district x type lag takes the time-adjusted price where the served lag map's cell for the
deed's district and type is >= 3 quarters before the deed's quarter, or absent (same rule as EXP=timeadjstale3).
Candidate stack and meta are swapped in memory only; nothing in models/ or data/processed is written.

  TIMEADJ_CSV=work/timeadj_features.csv PIT_STACK=models/candidates/ta17_A_s42 [STALE3=1] \
      python 08_score_pit_timeadj.py OUT.csv
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import norm  # noqa: E402

TA_COLS = ["ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
KEY = {"apartment": "apt", "residential_plot": "plot", "villa": "villa", "building": "bldg"}
qi = lambda q: (int(q) // 10) * 4 + int(q) % 10  # noqa: E731


def main():
    from fastapi.testclient import TestClient

    import api.main as M
    import refresh_riyadh_serving_lags as L
    import score_riyadh_deals_pit as PIT

    out_csv = Path(sys.argv[1])
    cand = Path(os.environ["PIT_STACK"])
    stale3 = os.environ.get("STALE3") == "1"
    plots_only = os.environ.get("PLOTS_ONLY") == "1"   # candidate trained with EXP=timeadjplots
    ta = pd.read_csv(os.environ["TIMEADJ_CSV"], encoding="utf-8-sig").drop_duplicates(["district_key", "ptype", "quarter_id"])
    TA = dict(zip(zip(ta.district_key, ta.ptype, ta.quarter_id), ta[TA_COLS].to_dict("records")))
    d = PIT.load_deeds()
    rows = pd.read_csv(L.SRC, encoding="utf-8-sig")
    ctx, n_fill = {}, [0]
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        S, sp = M._scorer, M._riyadh_spatial
        S._riyadh_shap_explainer = _NoShap()
        api_d = [sp._district_names[sp.district_index(r.lat, r.lon)] for r in d.itertuples()]
        d["api_district"] = api_d
        from api.riyadh_market import norm_district
        d["district_ok"] = [norm_district(a) == r.dk for a, r in zip(api_d, d.itertuples())]   # as the v17 scorer
        live_stack, live_meta = S._riyadh_stack, S._riyadh_meta
        stack = joblib.load(cand / "riyadh_stack.pkl")
        meta = {**live_meta, **json.loads((cand / "riyadh_meta.json").read_text(encoding="utf-8"))}
        is_ta = "ta_stale" in meta["feature_names"]     # False = baseline (v18) candidate: scored the same way, no injection
        print(f"candidate {cand.name}: {'timeadj' if is_ta else 'baseline'} ({len(meta['feature_names'])} features)")
        cur, cur_fb = live_meta["district_type_lag_map"], live_meta["city_type_lag_fallback"]
        M._riyadh_size_log("apartment", 100.0)
        M._riyadh_index_log(20264)                     # v18 serving: GASTAT roll-forward (L-42) off = raw model
        ser, M._RIYADH_INDEX["series"] = M._RIYADH_INDEX["series"], {}
        par, M._RIYADH_SIZE["par"] = M._RIYADH_SIZE["par"], {}
        orig = type(S).predict_riyadh

        def wrapped(self, **kw):
            if not is_ta:
                return orig(self, **kw)
            v = TA.get((norm(ctx["district"]), ctx["t"], ctx["q"]))
            if plots_only and ctx["t"] != "plot":
                v = None                                # EXP=timeadjplots: other types carry no timeadj features
            for col in TA_COLS:
                x = None if v is None else v[col]
                kw[col] = 0.0 if x is None or not np.isfinite(x) else float(x)
            tp = kw["ta_timeadj_psqm"]
            kw["log_ta_timeadj_psqm"] = float(np.log(tp)) if tp > 0 else 0.0
            if stale3 and tp > 0:
                e = self._riyadh_meta["district_type_lag_map"].get(f"{ctx['district']}|{ctx['t']}")
                age = 99 if not e or not e.get("quarter") else qi(ctx["q"]) - qi(e["quarter"])
                if age >= 3:
                    kw["district_type_lag1q_psqm"] = tp
                    n_fill[0] += 1
            return orig(self, **kw)

        S.predict_riyadh = wrapped.__get__(S)
        S._riyadh_stack, S._riyadh_meta = stack, meta
        preds = np.full(len(d), np.nan)
        try:
            for q, g in d.groupby("q"):
                lm, fb, last = L.build(asof=PIT.prev_quarter(q))
                assert last < q
                meta["district_type_lag_map"], meta["city_type_lag_fallback"] = lm, fb
                lkp, c1, c2 = PIT.district_lookup(rows, PIT.prev_quarter(q))
                S._riyadh_stack = {**stack, "district_lag_map": lkp, "city_lag1_median": c1, "city_lag2_median": c2}
                M._ratio_cache.clear()
                for i, r in zip(g.index, g.itertuples()):
                    ctx.update(district=r.api_district, t=KEY[r.ptype], q=int(q))
                    j = c.post("/predict/riyadh", json={"latitude": r.lat, "longitude": r.lon, "property_type": r.ptype,
                                                        "area_sqm": float(r.area)}).json()
                    preds[i] = j.get("predicted_price_sqm", np.nan)
                print(f"  {q}: {len(g)} deeds", flush=True)
        finally:
            S._riyadh_stack, S._riyadh_meta = live_stack, live_meta
            live_meta["district_type_lag_map"], live_meta["city_type_lag_fallback"] = cur, cur_fb
            M._RIYADH_SIZE["par"], M._RIYADH_INDEX["series"] = par, ser
            S.predict_riyadh = orig.__get__(S)
            M._ratio_cache.clear()
    d["pred_psqm"] = preds
    out = d[["deal_ref", "date", "q", "district_ar", "ptype", "area", "psqm", "bulk_n", "district_ok", "pred_psqm"]]
    out.dropna(subset=["pred_psqm"]).to_csv(out_csv, index=False, encoding="utf-8-sig")
    ok = out[out.district_ok]
    ape = (ok.pred_psqm / ok.psqm - 1).abs()
    print(f"wrote {out_csv.name}: stale3 fills {n_fill[0]} | raw MedAPE by quarter "
          + str(ape.groupby(ok.q).median().mul(100).round(2).to_dict()))


if __name__ == "__main__":
    main()
