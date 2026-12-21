"""
13_eval_v18_timeadj.py: v18 vs (a) v18 + timeadj features vs (b) v18 + timeadj + lag swap where the district x type
cell is >= 3 quarters old, 3 seeds each (42, 7, 2026; v18 baseline = repi_v18_s*, seed 42 = live v18), MedAPE % per type and stale vs fresh.

  G1  legal holdout (MOJ 2026 Q1-Q2 cells, 215 rows), stale = the run's own cell table has no same district x type
      cell in the 2 quarters before (last cell >= 3 quarters back, or none)
  G2  point-in-time MOJ deeds 2025 Q3 - 2026 Q1; served = raw x size adjustment refitted on that run's 2026 deeds
  Q2  2026 Q2 deeds; size adjustment fitted on 2026 Q1 only
      deed stale = the point-in-time served lag map's cell for the deed's district x type is >= 3 quarters before
      the deed's quarter, or absent (the rule config b uses)
Villas: 09_villa_check_timeadj.py (work/villa_check.txt).

  python research_notes/retrain_2026-12/scripts/13_eval_v18_timeadj.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path[:0] = [str(WT), str(WT / "scripts/serving_fits")]
import fit_riyadh_size_adjustment as A  # noqa: E402
import refresh_riyadh_serving_lags as L  # noqa: E402
import score_riyadh_deals_pit as PIT  # noqa: E402

SEEDS = [42, 7, 2026]
W = HERE.parent / "work_v18"
RUNS = {"v18": ("repi_v18_s{}", W / "pit/base_s{}.csv"),
        "a_timeadj": ("ta18_A_s{}", W / "pit/A_s{}.csv"),
        "b_timeadj_stale3": ("ta18_B_s{}", W / "pit/B_s{}.csv")}
DF_PKL = WT / "models/candidates/ta18_A_s42/df.pkl"   # v18 cell table (timeadj adds columns only)
KEY = {"apartment": "apt", "residential_plot": "plot"}
qi = lambda q: (int(q) // 10) * 4 + int(q) % 10  # noqa: E731


def mape(p, y):
    return float(np.median(np.abs(p / y - 1)) * 100) if len(y) else np.nan


def deed_stale(p):
    st = pd.Series(True, index=p.index)
    for q, g in p.groupby("q"):
        lm, _, _ = L.build(asof=PIT.prev_quarter(q))
        for i, r in zip(g.index, g.itertuples()):
            e = lm.get(f"{r.api_district}|{KEY[r.ptype]}")
            st[i] = e is None or not e.get("quarter") or qi(q) - qi(e["quarter"]) >= 3
    return st


def g1_stale(h, df):
    t = np.select([h.is_apartment == 1, h.is_residential_plot == 1, h.is_villa == 1], ["apt", "plot", "villa"], "bldg")
    df = df.assign(t=np.select([df.is_apartment == 1, df.is_residential_plot == 1, df.is_villa == 1], ["apt", "plot", "villa"], "bldg"))
    cells = df.groupby(["district_ar", "t"]).quarter_id.apply(lambda s: np.sort(np.unique([qi(x) for x in s])))
    out = []
    for d, tt, q in zip(h.district_ar, t, h.quarter_id):
        a = cells.get((d, tt))
        i = -1 if a is None else np.searchsorted(a, qi(q)) - 1
        out.append(i < 0 or qi(q) - a[i] >= 3)
    return np.array(out), t


def segs(pred, y, typ, stale):
    out = {"all": mape(pred, y)}
    for tname, tv in (("apt", "apt"), ("plot", "plot")):
        m = typ == tv
        out[tname] = mape(pred[m], y[m])
        out[f"{tname}_fresh"], out[f"{tname}_stale"] = mape(pred[m & ~stale], y[m & ~stale]), mape(pred[m & stale], y[m & stale])
    out["fresh"], out["stale"] = mape(pred[~stale], y[~stale]), mape(pred[stale], y[stale])
    return out


def main():
    df = pd.read_pickle(DF_PKL)
    base = None
    rows = []
    for run, (cdir, pit) in RUNS.items():
        for s in SEEDS:
            h = pd.read_csv(WT / "models/candidates" / cdir.format(s) / "holdout_preds_riyadh.csv", encoding="utf-8-sig")
            st, t = g1_stale(h, df)
            r = {"run": run, "seed": s, **{f"g1_{k}": v for k, v in segs(h.y_pred_psqm.values, h.y_true_psqm.values, t, st).items()}}
            p = pd.read_csv(str(pit).format(s), parse_dates=["date"], encoding="utf-8-sig")
            p = p[p.district_ok].reset_index(drop=True)
            if base is None:
                import api.main  # noqa: F401  (district names for the stale flag)
                from api.riyadh_market import norm_district
                lmq = L.build(asof=20262)[0]
                names = {norm_district(k.split("|")[0]): k.split("|")[0] for k in lmq}
                base = p[["deal_ref"]].copy()
                p["api_district"] = [names.get(norm_district(x), x) for x in p.district_ar]
                base["stale"] = deed_stale(p).values
                base = base.set_index("deal_ref").stale
            p["stale"] = p.deal_ref.map(base).fillna(True).astype(bool)
            g2 = p[p.q.between(20253, 20261)].copy()
            g2["pred_psqm"] = A.apply(g2, A.fit(p[p.q >= 20261]))
            q1, q2 = p[p.q == 20261], p[p.q == 20262].copy()
            q2["pred_psqm"] = A.apply(q2, A.fit(q1))
            for name, d in (("g2", g2), ("q2", q2)):
                ty = d.ptype.map(KEY).values
                r.update({f"{name}_{k}": v for k, v in segs(d.pred_psqm.values, d.psqm.values, ty, d.stale.values).items()})
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(W / "eval_v18_timeadj.csv", index=False)
    m = res.drop(columns="seed").groupby("run").mean().T.round(2)
    m = m[list(RUNS)]
    print(m.to_string())
    h = pd.read_csv(WT / "models/candidates/repi_v18_s42/holdout_preds_riyadh.csv", encoding="utf-8-sig")
    st, t = g1_stale(h, df)
    print("\nG1 rows stale/fresh by type:", pd.crosstab(t, st).to_dict())
    p = pd.read_csv(str(RUNS["v18"][1]).format(42), encoding="utf-8-sig")
    p = p[p.district_ok]
    p["stale"] = p.deal_ref.map(base)
    for name, d in (("G2", p[p.q.between(20253, 20261)]), ("Q2", p[p.q == 20262])):
        print(name, "deeds stale/fresh by type:", pd.crosstab(d.ptype, d.stale).to_dict())


if __name__ == "__main__":
    main()
