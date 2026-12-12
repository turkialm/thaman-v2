"""Point-in-time district x type lag features per Riyadh deal (has_lag, stale_q, cv) for riyadh_label_rules.py (L-28)."""
import sys, json
import numpy as np, pandas as pd
sys.path[:0] = ["scripts/serving_fits", "scripts/monitoring"]
import refresh_riyadh_serving_lags as L
from score_riyadh_deals_pit import prev_quarter
from backtest import riyadh_data
p = riyadh_data()
p["q"] = p.date.dt.year * 10 + p.date.dt.quarter
cur = json.load(open("models/riyadh_meta.json", encoding="utf-8"))["district_type_lag_map"]
old = {k: v for k, v in cur.items() if v.get("quarter") is None}
T = {"apartment": "apt", "residential_plot": "plot", "building": "bldg", "villa": "villa"}
qi = lambda q: (q // 10) * 4 + q % 10
rows = []
for q, g in p.groupby("q"):
    lm, fb, last = L.build(asof=prev_quarter(q)); m = {**old, **lm}
    for i, r in g.iterrows():
        v = m.get(f"{r.district_ar}|{T[r.ptype]}")
        rows.append((i, v is not None, (qi(q) - qi(v["quarter"])) if v and v.get("quarter") else (99 if v else -1),
                     (v.get("std1", np.nan) / v["lag1"]) if v and v.get("lag1") else np.nan))
f = pd.DataFrame(rows, columns=["i", "has_lag", "stale_q", "cv"]).set_index("i")
p = p.join(f)
p.to_pickle(sys.argv[1])
print(p[["has_lag", "stale_q", "cv"]].describe(include="all").to_string())
print(p.groupby("has_lag").size().to_dict(), p.stale_q.value_counts().head(8).to_dict())
