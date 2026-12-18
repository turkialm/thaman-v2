import sys
import numpy as np
import pandas as pd
r = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
def ape(c, m): return float(np.median(np.abs(r.loc[m, c] / r.loc[m, "psqm"] - 1)) * 100)
def bias(c, m): return float(np.median(np.log(r.loc[m, c] / r.loc[m, "psqm"])) * 100)
segs = {"all": r.psqm.notna(), "apartment": r.type.eq("apartment"), "plot_or_villa": r.type.eq("plot_or_villa")}
for q in sorted(r.q.unique()):
    segs[f"q{q}"] = r.q.eq(q)
rows = []
for name, cols in [("v16 raw", ["raw_v16"]), ("v16 served", ["served_v16"])] + \
        [(k, [f"raw_{k}_s{s}" for s in (42, 7, 2026, 1, 2, 3)]) for k in ("NSa", "NSb")]:
    for sg, m in segs.items():
        v = [ape(c, m) for c in cols]
        rows.append({"model": name, "seg": sg, "n": int(m.sum()), "medape": np.mean(v), "sd": np.std(v, ddof=1) if len(v) > 1 else 0,
                     "bias": np.mean([bias(c, m) for c in cols])})
t = pd.DataFrame(rows)
print(t.pivot_table(index=["seg", "n"], columns="model", values="medape", sort=False).round(2).to_string())
print(t.pivot_table(index="seg", columns="model", values="bias", sort=False).round(1).to_string())
print("sd", t[t.model.isin(["NSa", "NSb"])].groupby("model").sd.max().round(2).to_dict())
