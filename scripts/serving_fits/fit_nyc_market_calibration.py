"""
fit_nyc_market_calibration.py
=============================
Post-model market calibration for the frozen NYC v22 model: a log-offset per borough × building-class
letter, shrunk toward 0 for small groups (empirical Bayes):

    c_g = n_g / (n_g + k) · median_g( log y − log ŷ ),      price = ŷ · e^{c_g}

Fitted on unseen 2026 sales scored by the real serving pipeline (nyc_oot_2026_preds_raw.csv, written
by fit_conformal_nyc.py BEFORE calibration existed). Unit sales (one apartment's price against the
whole building's floor area) are excluded. Out-of-time check: fit Feb–Jun, test Jul–Oct.

  python scripts/serving_fits/fit_nyc_market_calibration.py [--k 10]
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/processed/nyc_oot_2026_preds_raw.csv"
SALES = ROOT / "data/raw/sales_geocoded.csv"
OUT = ROOT / "data/processed/nyc_market_calibration.json"


# 7+ unit rental buildings (walk-up C1/C2/C4/C5/C7/C9, elevator D1-D3/D5-D7/D9). In 2026 they sell far
# below the model in the Bronx, Brooklyn and Queens (rent-stabilised distress: Brooklyn C1 $23-108/sqft
# at the low end), but share the class letter with 2-3 family homes (C0), so they get their own group
# there. Out of time (3 splits, Jun/Jul/Aug): overall MedAPE better at each, no borough worse.
MF_CLASSES = ["C1", "C2", "C4", "C5", "C7", "C9", "D1", "D2", "D3", "D5", "D6", "D7", "D9"]
MF_BOROUGHS = [2, 3, 4]
# Bulk deeds (one price on >= 3 lots, same block/date) are 0.7% of the scored whole-building sales
# (portfolio sales, mostly BX/QN walk-ups). Dropping them from the fit changed out-of-time MedAPE by
# -0.02..+0.06 points on the Jun/Jul/Aug splits (2026-12-09): the median offsets already ignore them.
# Manhattan tried 2026-12-09 (C1 walk-ups +25% over after calibration): MN MedAPE 29.9 -> 31.3 (Jun split),
# 24.9 -> 29.4 (Jul), 22.5 -> 19.5 (Aug) on 28-56 MN test sales -> rejected (worse on 2 of 3). Manhattan's
# whole-building sample (93 sales) is too small for finer groups; recheck after a quarterly refresh.
# PLUTO lot fill tried 2026-12-13: 2025-26 rows of the API's nearby table (features.csv) have no assessed
# value / FAR (the 2025 append skipped those PLUTO fields), so _nyc_lot_attributes finds blanks; filled from
# PLUTO 25v4 by BBL (2025+ rows only; 1,375 of 7,999 2026 sales change). After calibration, overall MedAPE
# 15.88 -> 15.73 (Jun split), 15.64 -> 15.63 (Jul), 15.17 -> 15.04 (Aug), but Manhattan 29.9 -> 35.1, 24.9 -> 28.3,
# 22.5 -> 29.8 (42 test sales, worse on 3 of 3) -> rejected. Recheck when Manhattan has more whole-building sales.


def group(borough, bldgclass):
    c = str(bldgclass or " ").upper()
    return f"{borough}|{'MF' if c[:2] in MF_CLASSES and int(borough) in MF_BOROUGHS else c[0]}"


def keys(df):
    return pd.Series([group(b, c) for b, c in zip(df.borough, df.bldgclass)], index=df.index)


def offsets(df, k):
    g = df.groupby(keys(df)).r.agg(["median", "size"])
    return {key: round(float(m * n / (n + k)), 5) for key, (m, n) in g.iterrows()}


def score(df, off):
    c = keys(df).map(off).fillna(0.0)
    p = df.pred * np.exp(c)
    return (p / df.sale_price - 1).abs()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=10.0)
    ap.add_argument("--split", default="2026-07-01")
    a = ap.parse_args()
    p = pd.read_csv(RAW, parse_dates=["sale_date"])
    s = pd.read_csv(SALES, low_memory=False, parse_dates=["sale_date"],
                    usecols=["sale_date", "sale_price", "bldgclass", "borough", "apartment_number", "address"])
    m = p.merge(s.drop_duplicates(["sale_date", "sale_price", "bldgclass", "borough"]),
                on=["sale_date", "sale_price", "bldgclass", "borough"], how="left")
    unit = m.apartment_number.notna() | m.address.str.contains(",", na=False)
    m = m[~unit].copy()
    m["r"] = np.log(m.sale_price / m.pred)
    cal, test = m[m.sale_date < a.split], m[m.sale_date >= a.split]
    before, after = score(test, {}), score(test, offsets(cal, a.k))
    by = {b: [round(before[test.borough == b].median() * 100, 1), round(after[test.borough == b].median() * 100, 1)]
          for b in range(1, 6)}
    print(f"out-of-time ({len(cal)} fit → {len(test)} test): MedAPE {before.median():.2%} → {after.median():.2%}; "
          f"by borough [before, after] {by}")
    off = offsets(m, a.k)
    OUT.write_text(json.dumps({
        "method": "log-offset per borough|class letter (|MF = 7+ unit rentals in BX/BK/QN), shrunk n/(n+k)", "k": a.k,
        "mf_classes": MF_CLASSES, "mf_boroughs": MF_BOROUGHS,
        "fit_rows": int(len(m)), "period": [str(m.sale_date.min().date()), str(m.sale_date.max().date())],
        "temporal_check": {"fit_before": a.split, "test_rows": int(len(test)),
                           "medape_before": round(float(before.median() * 100), 2),
                           "medape_after": round(float(after.median() * 100), 2), "by_borough": by},
        "offsets": off, "fitted": date.today().isoformat()}, indent=2), encoding="utf-8")
    big = {k: f"{np.expm1(v):+.0%}" for k, v in off.items() if abs(v) > 0.05}
    print(f"wrote {OUT.name}: {len(off)} groups; |offset| > 5%: {big}")


if __name__ == "__main__":
    main()
