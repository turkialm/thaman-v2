"""
riyadh_label_rules.py
=====================
Compares Riyadh confidence-label rules out of time (ledger L-28): per split, ranges are fitted on deals
before it and each later deal gets a label; an inversion = a more confident label with a higher MedAPE
(overall + within each type, cells >= 30 deals). "served" = the rule the API uses (type-level width,
plots by price tier).

  python scripts/experiments/riyadh_label_features.py /tmp/lab.pkl   # point-in-time lag features per deal
  python scripts/experiments/riyadh_label_rules.py /tmp/lab.pkl
"""
import sys
import numpy as np, pandas as pd
sys.path[:0] = ["scripts/serving_fits", "scripts/monitoring"]
import fit_riyadh_size_adjustment as A
from fit_conformal_riyadh import fit_ranges
P = pd.read_pickle(sys.argv[1])
raw = pd.read_csv("data/processed/riyadh_deals_pit_preds_raw.csv", parse_dates=["date"])
ORDER = ["high", "medium", "low"]
def band(e): return np.where(e < 0.15, "high", np.where(e < 0.25, "medium", "low"))
def cells(d, rule):
    tier = pd.cut(d.pred_psqm, [0, 3000, 6000, np.inf], labels=["lt3k", "3k-6k", "gt6k"], right=False).astype(str)
    cvb = pd.cut(d.cv.fillna(-1), [-2, 0, 0.06, 0.12, np.inf], labels=["none", "tight", "mid", "wide"]).astype(str)
    return {"type|tier": d.ptype + "|" + tier, "type|lag": d.ptype + "|" + d.has_lag.astype(str),
            "type|lag|cv": d.ptype + "|" + cvb, "type|tier|lag": d.ptype + "|" + tier + "|" + d.has_lag.astype(str)}[rule]
def evaluate(split, rule):
    p = P.copy()
    p["pred_psqm"] = A.apply(p, A.fit(raw[raw.date < split]))
    p["ape"] = np.abs(p.psqm / p.pred_psqm - 1)
    cal, test = p[p.date < split].copy(), p[p.date >= split].copy()
    if rule in ("width (now)", "served"):
        p["score"] = np.abs(np.log(p.psqm / p.pred_psqm))
        g = p.ptype + "|" + pd.cut(p.pred_psqm, [0, 3000, 6000, np.inf], labels=["lt3k", "3k-6k", "gt6k"], right=False).astype(str)
        c = p.date < split
        t = fit_ranges(p.score[c], g[c], p.age[c], 0.2, 0.85)
        q = g[~c].map(lambda k: next(t[x] for x in (k, k.split("|")[0], "__all__") if x in t and np.isfinite(t[x])))
        if rule == "served":
            k = np.where(p.ptype[~c] == "residential_plot", g[~c], p.ptype[~c])
            q = pd.Series(k, index=g[~c].index).map(lambda x: next(t[y] for y in (x, x.split("|")[0], "__all__") if y in t and np.isfinite(t[y])))
        w = 2 * np.sinh(q); test["label"] = np.where(w < 0.61, "high", np.where(w < 1.05, "medium", "low"))
    else:
        cal["cell"], test["cell"] = cells(cal, rule), cells(test, rule)
        m = cal.groupby("cell").ape.agg(["median", "size"]); m = m[m["size"] >= 30]["median"]
        tm = cal.groupby("ptype").ape.median()
        test["label"] = band(test.cell.map(m).fillna(test.ptype.map(tm)).values)
    return test
def report(test):
    def viol(d):
        s = d.groupby("label").ape.agg(["median", "size"]).reindex(ORDER).dropna()
        s = s[s["size"] >= 30]["median"].values
        return int(sum(s[i] > s[i + 1] for i in range(len(s) - 1)))
    o = test.groupby("label").ape.agg(lambda s: f"{s.median()*100:.1f}%/{len(s)}").reindex(ORDER).fillna("-").tolist()
    v = viol(test) + sum(viol(g) for _, g in test.groupby("ptype"))
    within = {t: test[test.ptype == t].groupby("label").ape.agg(lambda s: f"{s.median()*100:.0f}/{len(s)}").reindex(ORDER).dropna().to_dict() for t in sorted(test.ptype.unique())}
    return o, v, within
for rule in ["served", "width (now)", "type|tier", "type|lag", "type|lag|cv", "type|tier|lag"]:
    tot = 0; lines = []
    for split in ["2026-05-01", "2026-07-01", "2026-09-01"]:
        o, v, w = report(evaluate(split, rule)); tot += v
        lines.append(f"   {split} H/M/L {o} inversions {v}  {w}")
    print(f"{rule}: total inversions {tot}"); print("\n".join(lines))
