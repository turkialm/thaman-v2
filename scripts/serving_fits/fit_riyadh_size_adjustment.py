"""
fit_riyadh_size_adjustment.py
=============================
Post-model size adjustment for Riyadh (the model itself is unchanged).

The model learns district x type x quarter prices (REGA averages, MOJ cell medians), so it has no notion
of a single property's size, but per-m2 prices fall with size. Per type:

    psqm = model psqm * exp(b_t * clip(log(area / a0_t), -1.5, 1.5) + c_t)     (Huber fit)

v17 (2026-12-18): fitted on MOJ open deeds only (the v14-v16 fit used Suhail deals, whose terms forbid
using its data). Deeds = data/processed/riyadh_moj_pit_preds_raw.csv (score_riyadh_deals_pit.py:
point-in-time RAW scores, no adjustment), district_ok, 2026 Q1 on (the quarters v17 never trained on).
MOJ has no type: < 250 m2 deeds are apartments, the rest residential plots (villas mixed in), so the plot
fit also prices villa-sized deeds. Villas and buildings: no typed deeds, left unadjusted.
Check: fit on deeds before --split (2026 Q1), test on later ones (2026 Q2).

Output: data/processed/riyadh_size_adjustment.json

  python scripts/serving_fits/fit_riyadh_size_adjustment.py [--split 2026-04-01]
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/processed/riyadh_moj_pit_preds_raw.csv"
FIT_FROM = 20261          # first quarter v17 never trained on (score_riyadh_deals_pit.OUT_OF_TIME_FROM)
OUT = ROOT / "data/processed/riyadh_size_adjustment.json"
CLIP = 1.5


def fit(df):
    out = {}
    for t, g in df.groupby("ptype"):
        a0 = float(np.log(g.area.median()))
        x = np.clip(np.log(g.area) - a0, -CLIP, CLIP).values.reshape(-1, 1)
        h = HuberRegressor().fit(x, np.log(g.psqm / g.pred_psqm).values)
        out[t] = {"log_a0": round(a0, 4), "a0_sqm": round(float(np.exp(a0)), 1),
                  "slope": round(float(h.coef_[0]), 4), "intercept": round(float(h.intercept_), 4), "n": int(len(g))}
    return out


def apply(df, par):
    f = np.ones(len(df))
    for t, p in par.items():
        m = (df.ptype == t).values
        f[m] = np.exp(p["slope"] * np.clip(np.log(df.area.values[m]) - p["log_a0"], -CLIP, CLIP) + p["intercept"])
    return df.pred_psqm * f


def crossfit_pred(df):
    """Size-adjusted price of each deed with the adjustment fitted on the OTHER quarters only (L-44): an error figure
    on the deeds the adjustment was fitted on is in-sample (2026 Q1-Q2: 22.33% in-sample vs 22.75% cross-fit)."""
    out = pd.Series(np.nan, index=df.index)
    for q in sorted(df.q.unique()):
        m = (df.q == q).to_numpy()
        out[m] = apply(df[m], fit(df[~m])).to_numpy()
    return out


def load():
    d = pd.read_csv(RAW, parse_dates=["date"], encoding="utf-8-sig")
    return d[d.district_ok & (d.q >= FIT_FROM)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2026-04-01")
    a = ap.parse_args()
    d = load()
    cal, test = d[d.date < a.split], d[d.date >= a.split]
    adj = apply(test, fit(cal))
    ape0, ape1 = np.abs(test.pred_psqm / test.psqm - 1), np.abs(adj / test.psqm - 1)
    check = {"fit_before": a.split, "test_deals": int(len(test)),
             "medape_before": round(float(ape0.median() * 100), 2), "medape_after": round(float(ape1.median() * 100), 2),
             "bias_after_pct": round(float(np.expm1(np.median(np.log(adj / test.psqm))) * 100), 1),
             "by_type": {t: [round(float(ape0[test.ptype == t].median() * 100), 1), round(float(ape1[test.ptype == t].median() * 100), 1)]
                         for t in sorted(test.ptype.unique())}}
    par = fit(d)
    OUT.write_text(json.dumps({"fitted": date.today().isoformat(), "clip": CLIP, "check": check, "types": par}, indent=2),
                   encoding="utf-8")
    print(json.dumps(check))
    print({t: f"a0 {p['a0_sqm']} m2, elasticity {p['slope']}, level {np.expm1(p['intercept']):+.1%}" for t, p in par.items()})


if __name__ == "__main__":
    main()
