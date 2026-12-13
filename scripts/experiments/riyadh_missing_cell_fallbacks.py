"""Missing district x type cells (L-31/L-32): how should a deal be priced when its district has no lag for its type?

Point in time: each deal is scored with the lag map built from data before its quarter (rule 1), through the
real API, three ways: city-wide type price (served for apartments/buildings), (A) district's other types x
city type ratio (served for plots, L-32), (B) median of the 3 nearest districts with the type.

  python scripts/experiments/riyadh_missing_cell_fallbacks.py --count        # cheap: no-cell deals per type
  python scripts/experiments/riyadh_missing_cell_fallbacks.py [out.csv]      # full A/B (~minutes)

Decision rule (2026-12-13): switch apartments to (B) only once >= 50 distinct no-cell apartment deals
exist (22 then; B 20.0% vs city 38.1%) and B still wins on the mean of all quarters.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
APT_BAR = 50
import sys, json, contextlib, io
import numpy as np, pandas as pd
sys.path[:0] = [str(ROOT), str(ROOT / "scripts/serving_fits"), str(ROOT / "scripts/monitoring")]
import refresh_riyadh_serving_lags as L
from score_riyadh_deals_pit import prev_quarter, DEALS, POLYS
from fit_conformal_riyadh import market_deals
from api.riyadh_market import norm_district
from shapely.geometry import shape
TYPES = ["apt", "villa", "plot", "bldg"]
SHORT = {"apartment": "apt", "villa": "villa", "residential_plot": "plot", "building": "bldg"}
cent = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point()
        for f in json.loads(POLYS.read_text(encoding="utf-8"))["features"]}

def count_missing(deals=None):
    """Distinct market deals (bulk batches once) whose district x type cell is missing point in time."""
    deals = pd.read_csv(DEALS, parse_dates=["date"]) if deals is None else deals
    deals["q"] = deals.date.dt.year * 10 + deals.date.dt.quarter
    old = {k: v for k, v in json.loads((ROOT / "models/riyadh_meta.json").read_text(encoding="utf-8"))["district_type_lag_map"].items()
           if v.get("quarter") is None}
    miss = []
    for q, g in deals.groupby("q"):
        with contextlib.redirect_stdout(io.StringIO()):
            lm, _, _ = L.build(asof=prev_quarter(q))
        lm = {**old, **lm}
        miss.append(g[[f"{d}|{SHORT[t]}" not in lm for d, t in zip(g.district_ar, g.ptype)]])
    m = pd.concat(miss)
    m["pred_psqm"] = m.psqm
    return market_deals(m).ptype.value_counts().to_dict()


if __name__ == "__main__" and "--count" in sys.argv:
    n = count_missing()
    a = n.get("apartment", 0)
    print(f"[missing cells] distinct no-cell deals by type {n}; apartments {a} / {APT_BAR}"
          + ("  -> run the full A/B now (nearest-district fill for apartments)" if a >= APT_BAR else ""))
    sys.exit(0)

from fastapi.testclient import TestClient
import api.main as M
with contextlib.redirect_stdout(io.StringIO()):
    c = TestClient(M.app); c.__enter__()
class _NoShap:
    def explain_row(self, x): return np.zeros(x.shape[1]), 0.0
M._scorer._riyadh_shap_explainer = _NoShap()
meta = M._scorer._riyadh_meta
cur, cur_fb = dict(meta["district_type_lag_map"]), dict(meta["city_type_lag_fallback"])
old = {k: v for k, v in cur.items() if v.get("quarter") is None}
def fill_ratio(lm):
    """A: missing (d,t) = geometric mean over other types o of lag_o x median_d'(lag_t/lag_o)"""
    out = {}; ds = {k.rsplit("|", 1)[0] for k in lm}
    ratio = {}
    for t in TYPES:
        for o in TYPES:
            if o == t: continue
            r = [lm[f"{d}|{t}"]["lag1"] / lm[f"{d}|{o}"]["lag1"] for d in ds if f"{d}|{t}" in lm and f"{d}|{o}" in lm and lm[f"{d}|{o}"]["lag1"]]
            if len(r) >= 10: ratio[(t, o)] = float(np.median(r))
    for d in ds:
        for t in TYPES:
            if f"{d}|{t}" in lm: continue
            src = [(o, ratio[(t, o)]) for o in TYPES if (t, o) in ratio and f"{d}|{o}" in lm]
            if not src: continue
            l1 = np.exp(np.mean([np.log(lm[f"{d}|{o}"]["lag1"] * r) for o, r in src]))
            l2 = np.exp(np.mean([np.log(lm[f"{d}|{o}"].get("lag2", lm[f"{d}|{o}"]["lag1"]) * r) for o, r in src]))
            out[f"{d}|{t}"] = {"lag1": round(float(l1), 1), "lag2": round(float(l2), 1), "std1": lm[f"{d}|{src[0][0]}"]["std1"]}
    return {**lm, **out}
def fill_nbr(lm, all_districts, k=3):
    """B: missing (d,t) = median lag of the k nearest districts that have type t"""
    out = {}
    for t in TYPES:
        have = [(k_.rsplit("|", 1)[0], v) for k_, v in lm.items() if k_.endswith("|" + t) and norm_district(k_.rsplit("|", 1)[0]) in cent]
        if not have: continue
        xy = np.array([[cent[norm_district(d)].x, cent[norm_district(d)].y] for d, _ in have])
        for d in all_districts:
            if f"{d}|{t}" in lm or norm_district(d) not in cent: continue
            p = cent[norm_district(d)]
            idx = np.argsort(np.hypot(xy[:, 0] - p.x, xy[:, 1] - p.y))[:k]
            vs = [have[i][1] for i in idx]
            out[f"{d}|{t}"] = {"lag1": round(float(np.median([v["lag1"] for v in vs])), 1),
                               "lag2": round(float(np.median([v.get("lag2", v["lag1"]) for v in vs])), 1),
                               "std1": round(float(np.median([v["std1"] for v in vs])), 1)}
    return {**lm, **out}
deals = pd.read_csv(DEALS, parse_dates=["date"])
deals["q"] = deals.date.dt.year * 10 + deals.date.dt.quarter
res = []
def post(r):
    pt = cent.get(norm_district(r.district_ar))
    if pt is None: return (np.nan, None)
    j = c.post("/predict/riyadh", json={"latitude": pt.y, "longitude": pt.x, "property_type": r.ptype, "area_sqm": float(r.area)}).json()
    return j.get("predicted_price_sqm"), tuple(j.get("valuation_warnings") or [])
try:
    for q, g in deals.groupby("q"):
        lm, fb, _ = L.build(asof=prev_quarter(q)); lm = {**old, **lm}
        g = g[[f"{d}|{SHORT[t]}" not in lm for d, t in zip(g.district_ar, g.ptype)]].copy()
        if g.empty: continue
        all_d = {k.rsplit("|", 1)[0] for k in lm}
        for name, m in (("city", lm), ("ratio", fill_ratio(lm)), ("nbr", fill_nbr(lm, all_d))):
            meta["district_type_lag_map"] = m; meta["city_type_lag_fallback"] = fb
            out = [post(r) for r in g.itertuples()]
            g[name] = [o[0] for o in out]
            if name == "city": g["warn"] = [o[1] for o in out]
        res.append(g)
finally:
    meta["district_type_lag_map"], meta["city_type_lag_fallback"] = cur, cur_fb
m = pd.concat(res)
m = m[m.warn.apply(lambda w: w is not None and "RIYADH_NO_DISTRICT_TYPE" in w)].dropna(subset=["city"])
m["pred_psqm"] = m.city; m = market_deals(m)
e = lambda g, col: round(float(np.median(np.abs(g.psqm / g[col] - 1))) * 100, 1)
bias = lambda g, col: round(float(np.expm1(np.median(np.log(g.psqm / g[col])))) * 100, 1)
cols = ["city", "ratio", "nbr"]
print("n", len(m), "ALL MedAPE", {k: e(m, k) for k in cols}, "bias", {k: bias(m, k) for k in cols})
for t, g in m.groupby("ptype"): print(f"{t[:6]:6s} n={len(g):4d}", {k: e(g, k) for k in cols}, "bias", {k: bias(g, k) for k in cols}, "districts", g.district_ar.nunique())
for q, g in m.groupby("q"): print(q, len(g), {k: e(g, k) for k in cols})
m.to_csv(sys.argv[1] if len(sys.argv) > 1 else ROOT / "models/candidates/missing_cell_fallbacks.csv", index=False)
