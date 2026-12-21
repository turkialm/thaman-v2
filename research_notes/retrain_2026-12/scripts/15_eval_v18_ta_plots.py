"""
15_eval_v18_ta_plots.py: v18 vs v18 + time-adjusted district price for residential plots only (EXP=timeadjplots),
3 seeds each (42, 7, 2026; v18 baseline = repi_v18_s*, seed 42 = live v18), MedAPE % per type (all / apt / plot).

  G1     legal holdout: MOJ 2026 Q1-Q2 district x type x quarter cells (215 rows)
  D      single deeds 2026 Q1-Q2 (point in time); served = raw x size adjustment fitted on the same deeds
         (the production rule: fit_riyadh_size_adjustment.py fits on 2026 deeds)
  Q1     2026 Q1 deeds, raw model (fully out of training; no size fit on them)
  Q2     2026 Q2 deeds; served with the size adjustment fitted on 2026 Q1 only
  2025 Q3-Q4 deeds are not used (their cells are in training).

  python research_notes/retrain_2026-12/scripts/15_eval_v18_ta_plots.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path[:0] = [str(WT), str(WT / "scripts/serving_fits")]
import fit_riyadh_size_adjustment as A  # noqa: E402

SEEDS = [42, 7, 2026]
W = HERE.parent / "work_v18"
RUNS = {"v18": ("repi_v18_s{}", W / "pit/base_s{}.csv"),
        "plots_ta": ("ta18_P_s{}", W / "pit/P_s{}.csv")}
KEY = {"apartment": "apt", "residential_plot": "plot"}


def mape(p, y):
    return float(np.median(np.abs(p / y - 1)) * 100) if len(y) else np.nan


def segs(pred, y, typ):
    return {"all": mape(pred, y), "apt": mape(pred[typ == "apt"], y[typ == "apt"]),
            "plot": mape(pred[typ == "plot"], y[typ == "plot"])}


def main():
    rows, counts = [], {}
    for run, (cdir, pit) in RUNS.items():
        for s in SEEDS:
            h = pd.read_csv(WT / "models/candidates" / cdir.format(s) / "holdout_preds_riyadh.csv", encoding="utf-8-sig")
            t = np.select([h.is_apartment == 1, h.is_residential_plot == 1], ["apt", "plot"], "other")
            r = {"run": run, "seed": s, **{f"G1_{k}": v for k, v in segs(h.y_pred_psqm.values, h.y_true_psqm.values, t).items()}}
            p = pd.read_csv(str(pit).format(s), parse_dates=["date"], encoding="utf-8-sig")
            p = p[p.district_ok & p.q.isin([20261, 20262])].reset_index(drop=True)
            q1, q2 = p[p.q == 20261].copy(), p[p.q == 20262].copy()
            d = p.copy()
            d["pred_psqm"] = A.apply(d, A.fit(d))
            q2["pred_psqm"] = A.apply(q2, A.fit(q1))
            for name, x in (("D", d), ("Q1", q1), ("Q2", q2)):
                ty = x.ptype.map(KEY).values
                r.update({f"{name}_{k}": v for k, v in segs(x.pred_psqm.values, x.psqm.values, ty).items()})
                counts[name] = {"all": len(x), **x.ptype.map(KEY).value_counts().to_dict()}
            counts["G1"] = {"all": len(h), **pd.Series(t).value_counts().to_dict()}
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(W / "eval_v18_ta_plots.csv", index=False)
    cols = [c for c in res.columns if c not in ("run", "seed")]
    base = res[res.run == "v18"].set_index("seed")[cols]
    new = res[res.run == "plots_ta"].set_index("seed")[cols]
    diff = new - base
    out = pd.DataFrame({"v18_mean": base.mean(), "v18_sd": base.std(ddof=1), "plots_mean": new.mean(),
                        "diff_mean": diff.mean(), "diff_s42": diff.loc[42], "diff_s7": diff.loc[7], "diff_s2026": diff.loc[2026],
                        "seeds_better": (diff < 0).sum()}).round(2)
    print(out.to_string())
    print("\nrows:", counts)


if __name__ == "__main__":
    main()
