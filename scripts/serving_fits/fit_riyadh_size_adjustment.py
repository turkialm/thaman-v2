"""
fit_riyadh_size_adjustment.py
=============================
Post-model size adjustment for Riyadh (the model itself is unchanged).

v14 learns district x type x quarter MEDIAN prices, so it has no notion of a single property's size,
but per-m2 prices fall with size: on 5,500 Suhail deals scored through serving, small apartments
(< 88 m2) sold at 1.42x the prediction and large plots (> 550 m2) at 0.81x. Per type:

    psqm = model psqm * exp(b_t * clip(log(area / a0_t), -1.5, 1.5) + c_t)     (Huber fit)

Out of time on identical deals (fit before / test after; 3 splits): MedAPE 24.7 -> 20.6% (Apr),
25.3 -> 20.4% (Jul), 25.8 -> 22.1% (Sep), bias ~0. Slope-only left +6-7% bias. Villas: no deals,
left unadjusted (REGA Q1 2026 city check is +1% without it).

Buildings (25% MedAPE, the worst type) checked 2026-12-09: after this adjustment they are unbiased by
size band, district price tier and quarter (actual/pred 0.96-1.10); the error is dispersion. A separate
slope above 800 m2 and a district-tier term both missed the bar (>= 2 points on all 3 splits): building
MedAPE 25.7/25.1/25.0 -> hinge 25.6/25.2/25.0, tier 25.8/24.7/25.2. Not adopted. The missing signal is
the building itself (age, floors, finish), which the deal data does not carry.

Input: data/processed/riyadh_deals_serving_preds_raw.csv (deals scored BEFORE this adjustment existed;
fit_conformal_riyadh.py now writes adjusted predictions, so never refit on those).
Output: data/processed/riyadh_size_adjustment.json

  python scripts/serving_fits/fit_riyadh_size_adjustment.py [--split 2026-07-01]
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/processed/riyadh_deals_serving_preds_raw.csv"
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2026-07-01")
    a = ap.parse_args()
    d = pd.read_csv(RAW, parse_dates=["date"])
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
