"""Riyadh: can the GASTAT price index keep prices current while the open deed lags age? (local research)

From 2027 Q1 Riyadh's district x type lags (MOJ open deeds) end 2026 Q2, so they are >= 2 quarters behind every
request (MOJ moved Riyadh to the Real Estate Registry). GASTAT keeps publishing its Real Estate Price Index
(REPI_2026_Q3.xlsx: national sector series + a Riyadh-region series, 2021 Q1 - 2026 Q3).

Simulation on the unseen 2026 MOJ deeds (v18 trained through 2025 Q4), point in time (L-12): a deed of quarter q is
scored with the serving lag map and the stack's district lookup rebuilt as of q - k (k = 1 normal, 2-3 stale), and:
  V0 rei_stale   REI feature as of the lag map (nobody refreshes it; today it is even older: 2025 Q3)
  V1 rei_fresh   REI feature = latest GASTAT quarter before q (the trainer's rule; a data refresh, no model change)
  +R             price x Riyadh-region index(q-1) / index(q-k)       (roll the stale lags forward)
  +N             price x national residential type index(q-1) / index(q-k) (apartment / plot series)
Raw model (size adjustment off, as score_riyadh_deals_pit.py), deeds whose point resolves to their district only.

  python research_notes/riyadh_repi_2026-12/stale_index_eval.py [models/candidates/<run>]   # default: shipped v18
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
OUT = Path(__file__).resolve().parent
XLSX = ROOT / "data/new_data_2026-12-09/riyadh/gastat_rei/REPI_2026_Q3.xlsx"
QN = {"الربع الأول": 1, "الربع الثاني": 2, "الربع الثالث": 3, "الربع الرابع": 4}
TEST_Q = [20261, 20262]
KS = [1, 2, 3]


def prev_q(q, back=1):
    y, k = divmod(int(q), 10)
    i = y * 4 + (k - 1) - back
    return (i // 4) * 10 + i % 4 + 1


def gastat():
    x = pd.ExcelFile(XLSX)

    def series(sheet, cols, hdr_end):
        d, out, yr = x.parse(sheet, header=None), {}, None
        for i in range(hdr_end, len(d)):
            y = str(d.iloc[i, 0]).strip()
            if y[:4].isdigit():
                yr = int(float(y[:4]))
            q = QN.get(str(d.iloc[i, 1]).strip())
            if q and yr:
                out[yr * 10 + q] = {n: float(str(d.iloc[i, c]).strip()) for n, c in cols.items()}
        return pd.DataFrame(out).T.sort_index()
    nat = series("2", {"total": 5, "plot": 8, "villa": 11, "apartment": 14}, 11)
    reg = series("3", {"riyadh": 5}, 11)
    return nat.join(reg)


def main(cand=None):
    import pickle

    from fastapi.testclient import TestClient

    import api.main as M
    import refresh_riyadh_serving_lags as L
    from api.riyadh_market import norm_district
    from score_riyadh_deals_pit import district_lookup, load_deeds

    G = gastat()
    meta0 = json.loads((ROOT / "models/riyadh_meta.json").read_text(encoding="utf-8"))["rei_clean"]
    assert np.allclose(G.loc[meta0["quarters"], "total"], meta0["total"]), "GASTAT xlsx != served rei_clean"

    def rei_upto(q_last):
        g = G[G.index <= q_last]
        return {"quarters": [int(v) for v in g.index], "total": g.total.tolist(), "apartment": g.apartment.tolist()}

    d = load_deeds()
    d = d[d.q.isin(TEST_Q)].reset_index(drop=True)
    rows = pd.read_csv(L.SRC, encoding="utf-8-sig")
    res = []
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        S, sp = M._scorer, M._riyadh_spatial
        S._riyadh_shap_explainer = _NoShap()
        api_d = [sp._district_names[sp.district_index(r.lat, r.lon)] for r in d.itertuples()]
        d["district_ok"] = [norm_district(a) == r.dk for a, r in zip(api_d, d.itertuples())]
        if cand:   # a seed run of the same recipe: its stack and meta (serving tables are rebuilt below anyway)
            S._riyadh_stack = pickle.load(open(ROOT / cand / "riyadh_stack.pkl", "rb"))
            S._riyadh_meta = json.loads((ROOT / cand / "riyadh_meta.json").read_text(encoding="utf-8"))
        meta, stack = S._riyadh_meta, S._riyadh_stack
        keep = {k: meta[k] for k in ("district_type_lag_map", "city_type_lag_fallback", "rei_clean")}
        M._riyadh_size_log("apartment", 100.0)
        par, M._RIYADH_SIZE["par"] = M._RIYADH_SIZE["par"], {}
        try:
            for k in KS:
                for rei in ("stale", "fresh"):
                    pred = np.full(len(d), np.nan)
                    for q, g in d.groupby("q"):
                        asof = prev_q(q, k)
                        lm, fb, last = L.build(asof=asof)
                        meta["district_type_lag_map"], meta["city_type_lag_fallback"] = lm, fb
                        meta["rei_clean"] = rei_upto(asof if rei == "stale" else prev_q(q))
                        lkp, c1, c2 = district_lookup(rows, asof)
                        S._riyadh_stack = {**stack, "district_lag_map": lkp, "city_lag1_median": c1, "city_lag2_median": c2}
                        M._ratio_cache.clear()
                        for i, r in zip(g.index, g.itertuples()):
                            j = c.post("/predict/riyadh", json={"latitude": r.lat, "longitude": r.lon,
                                                                "property_type": r.ptype, "area_sqm": float(r.area)}).json()
                            pred[i] = j.get("predicted_price_sqm", np.nan)
                    rr = d[["deal_ref", "q", "ptype", "area", "psqm", "bulk_n", "district_ok"]].assign(k=k, rei=rei, pred=pred)
                    asof = rr.q.map(lambda q, k=k: prev_q(q, k))
                    pub = rr.q.map(prev_q)
                    rr["f_riyadh"] = G.riyadh.reindex(pub).to_numpy() / G.riyadh.reindex(asof).to_numpy()
                    nt = np.where(rr.ptype == "apartment", "apartment", "plot")
                    rr["f_national"] = [G.loc[p, t] / G.loc[a, t] for p, a, t in zip(pub, asof, nt)]
                    res.append(rr)
                    print(f"k={k} rei={rei} done", flush=True)
        finally:
            meta.update(keep)
            S._riyadh_stack, M._RIYADH_SIZE["par"] = stack, par
            M._ratio_cache.clear()
    r = pd.concat(res, ignore_index=True)
    tag = "" if not cand else "_" + Path(cand).name
    r.to_csv(OUT / f"stale_index_preds{tag}.csv.gz", index=False)
    summarize(r, tag)


def summarize(r, tag=""):
    r = r[r.district_ok & r.pred.notna()]
    rows = []
    for (k, rei), g in r.groupby(["k", "rei"]):
        for adj in ("none", "riyadh", "national"):
            p = g.pred * (1 if adj == "none" else g[f"f_{adj}"])
            for seg, mk in (("all", g.ptype.notna()), ("apartment", g.ptype == "apartment"), ("plot_or_villa", g.ptype != "apartment"),
                            ("single_deeds", g.bulk_n == 1)):
                ape = (p[mk] / g.psqm[mk] - 1).abs()
                for q in ("all", *TEST_Q):
                    m = ape if q == "all" else ape[g.q[mk] == q]
                    rows.append({"k": k, "rei": rei, "adjust": adj, "segment": seg, "quarter": q, "n": len(m),
                                 "medape": round(float(m.median() * 100), 2),
                                 "bias": round(float(np.median(np.log(p[mk] / g.psqm[mk])) * 100), 2) if q == "all" else None})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / f"stale_index_summary{tag}.csv", index=False)
    v = s[(s.quarter == "all")].pivot_table(index=["segment", "k"], columns=["rei", "adjust"], values="medape")
    print(v.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
