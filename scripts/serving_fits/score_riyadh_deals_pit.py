"""
Point-in-time scores of the Riyadh MOJ open deeds (ledger L-19), through the real app.

    python scripts/serving_fits/score_riyadh_deals_pit.py

Deeds: data/processed/riyadh_moj_deeds.csv (scripts/data_riyadh/clean_moj_deeds.py; MOJ open data,
2025 Q3 -> 2026 Q2). MOJ has no property type since 2023: < 250 m2 is scored as an apartment, the rest as a
residential plot (plots and villas mixed). Each deed is placed at its district's point (polygon or centroid)
and kept only when the app resolves that point to the deed's district (district_ok).

Today's lag maps include the deed's own quarter (the newest cells are built from these very deeds), so
every quarter is re-scored with the serving lag map AND the stack's district lag lookup rebuilt from rows
strictly before it (refresh_riyadh_serving_lags.build(asof=previous quarter), the trainer's lookup rule),
size adjustment off (raw model). Each deed is sent with its own year and quarter (the app's default is today's
quarter, whose season features would change with the day the script runs). SHAP is stubbed (price unaffected). ~3 min.

Caveat: the shipped model (v17) trained on cells up to 2025 Q4, which include 2025 Q3 (REGA) and 2025 Q4
(MOJ) cells built from these deeds; only 2026 Q1-Q2 deeds are fully out of time. The serving fits
(size adjustment, ranges, district error table) therefore use 2026 deeds only (OUT_OF_TIME_FROM).

Output: data/processed/riyadh_moj_pit_preds_raw.csv
  deal_ref, date, q, district_ar, ptype, area, psqm, bulk_n, district_ok, pred_psqm, warnings
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
DEEDS = ROOT / "data/processed/riyadh_moj_deeds.csv"
DEEDS_IQR = ROOT / "data/processed/riyadh_moj_deeds_iqr_outliers.csv"   # L-45: scored too (iqr_out = True)
OUT = ROOT / "data/processed/riyadh_moj_pit_preds_raw.csv"
PTYPE = {"apartment": "apartment", "plot_or_villa": "residential_plot"}
OUT_OF_TIME_FROM = 20261          # first quarter the shipped model never trained on


def prev_quarter(q: int) -> int:
    return q - 1 if q % 10 > 1 else (q // 10 - 1) * 10 + 4


def district_lookup(rows: pd.DataFrame, asof: int):
    """The trainer's 'district lag lookup' (stack pickle) from rows with quarter_id <= asof."""
    d = rows[rows.quarter_id <= asof]
    dq = d.groupby(["district_ar", "quarter_id"]).y_true_psqm.median().rename("m").reset_index().sort_values("quarter_id")
    lkp = {}
    for dist, g in dq.groupby("district_ar"):
        if len(g) >= 2:
            l1, l2 = float(g.m.iloc[-1]), float(g.m.iloc[-2])
            lkp[dist] = {"lag1": l1, "lag2": l2, "momentum": l1 - l2}
    city = dq.groupby("quarter_id").m.median()
    return lkp, float(city.iloc[-1]), float(city.iloc[-2])


def load_deeds() -> pd.DataFrame:
    d = pd.read_csv(DEEDS, parse_dates=["date"], encoding="utf-8-sig").assign(iqr_out=False)
    if DEEDS_IQR.exists():      # deeds the cleaner's IQR rule dropped by their own price: a request is never dropped
        d = pd.concat([d, pd.read_csv(DEEDS_IQR, parse_dates=["date"], encoding="utf-8-sig").assign(iqr_out=True)],
                      ignore_index=True)
    d["ptype"] = d.type.map(PTYPE)
    return d.rename(columns={"area_sqm": "area"}).reset_index(drop=True)


def main():
    from fastapi.testclient import TestClient

    import api.main as M
    import refresh_riyadh_serving_lags as L
    from api.riyadh_market import norm_district

    d = load_deeds()
    rows = pd.read_csv(L.SRC, encoding="utf-8-sig")
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        S, sp = M._scorer, M._riyadh_spatial
        S._riyadh_shap_explainer = _NoShap()
        S._riyadh_plots_shap_explainer = _NoShap()          # hybrid plots stack (riyadh_stack_plots.pkl)
        api_d = [sp._district_names[sp.district_index(r.lat, r.lon)] for r in d.itertuples()]
        d["district_ok"] = [norm_district(a) == r.dk for a, r in zip(api_d, d.itertuples())]
        meta, stack = S._riyadh_meta, S._riyadh_stack
        cur, cur_fb = meta["district_type_lag_map"], meta["city_type_lag_fallback"]
        cur_asof, index_log = meta.get("serving_lags_asof_quarter"), M._riyadh_index_log
        M._riyadh_size_log("apartment", 100.0)
        par, M._RIYADH_SIZE["par"] = M._RIYADH_SIZE["par"], {}          # raw model: no size adjustment
        preds, warns = np.full(len(d), np.nan), [""] * len(d)
        try:
            for q, g in d.groupby("q"):
                asof = prev_quarter(q)
                lm, fb, last = L.build(asof=asof)
                assert last < q, "lag map must end before the deeds' quarter"
                meta["district_type_lag_map"], meta["city_type_lag_fallback"] = lm, fb
                # L-44: the GASTAT roll-forward runs from this lag map's quarter to the latest index published
                # before the deed's quarter, never to today's (today's index would look ahead).
                meta["serving_lags_asof_quarter"] = last
                M._riyadh_index_log = lambda _today, _q=int(q): index_log(_q)
                lkp, c1, c2 = district_lookup(rows, asof)
                S._riyadh_stack = {**stack, "district_lag_map": lkp, "city_lag1_median": c1, "city_lag2_median": c2}
                M._ratio_cache.clear()
                for i, r in zip(g.index, g.itertuples()):
                    j = c.post("/predict/riyadh", json={"latitude": r.lat, "longitude": r.lon, "property_type": r.ptype,
                                                        "area_sqm": float(r.area),
                                                        "year": int(q) // 10, "quarter": int(q) % 10}).json()
                    preds[i] = j.get("predicted_price_sqm", np.nan)
                    warns[i] = ";".join(j.get("valuation_warnings") or [])
                print(f"  {q}: {len(g)} deeds, lags as of {last}", flush=True)
        finally:
            meta["district_type_lag_map"], meta["city_type_lag_fallback"] = cur, cur_fb
            meta["serving_lags_asof_quarter"], M._riyadh_index_log = cur_asof, index_log
            S._riyadh_stack, M._RIYADH_SIZE["par"] = stack, par
            M._ratio_cache.clear()
    d["pred_psqm"], d["warnings"] = preds, warns
    out = d[["deal_ref", "date", "q", "district_ar", "ptype", "area", "psqm", "bulk_n", "district_ok", "iqr_out",
             "pred_psqm", "warnings"]].dropna(subset=["pred_psqm"])
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    ok = out[out.district_ok]
    ape = (ok.pred_psqm / ok.psqm - 1).abs()
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} deeds, {len(ok)} district_ok) | raw MedAPE by quarter "
          + str(ape.groupby(ok.q).median().mul(100).round(2).to_dict()))


if __name__ == "__main__":
    main()
