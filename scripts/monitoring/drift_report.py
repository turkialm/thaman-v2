"""
Drift report, both cities (Phase 4, learning engine).

    python scripts/monitoring/drift_report.py [--json out.json]

Two questions per month of new sales:
  1. Did the PRICES drift away from what we serve?  Median actual/pred per month of the served pipeline
     replayed walk-forward (backtest.py, quarterly refits = the refresh cadence), and its trend.
     ALERT when |median ratio − 1| > 10% in one of the last 3 months (older months are history, listed
     under `history`) or the trend exceeds 1.5 pp/month (last 6 months).
  2. Did the INPUT mix move?  Population Stability Index (PSI) vs a reference period: < 0.10 stable,
     0.10–0.25 moderate, > 0.25 major. Diagnostic only, never an alert by itself: Riyadh's deal mix moves
     every quarter (new projects) while the error does not; input drift that leaves the error flat is not
     a reason to act (ledger L-20). Read it to explain a bias alert.

NYC:    reference = 2025 building sales passing the SAME selection as the scored 2026 sales
        (fit_conformal_nyc.run_predictions: served types, $100k–30M, year built, floors; buildings only).
Riyadh: reference = 2025 H2 deals; months = 2026 deals, point-in-time scores (ledger L-19).
Exit code 1 on any alert, like accuracy_monitor.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
import backtest  # noqa: E402

PSI_MAJOR, BIAS_ALERT, TREND_ALERT, TREND_MONTHS, ALERT_MONTHS, MIN_N = 0.25, 0.10, 1.5, 6, 3, 100


def psi(ref, cur, bins=None) -> float:
    """PSI; numeric → reference deciles, categorical (bins=None and object dtype) → categories."""
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    if ref.dtype == object or bins == "cat":
        cats = sorted(set(ref) | set(cur), key=str)
        a, b = ref.value_counts(normalize=True).reindex(cats, fill_value=0), cur.value_counts(normalize=True).reindex(cats, fill_value=0)
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        a = pd.Series(np.histogram(ref, edges)[0] / len(ref))
        b = pd.Series(np.histogram(cur, edges)[0] / len(cur))
    a, b = a.clip(lower=1e-4), b.clip(lower=1e-4)
    return round(float(((b - a) * np.log(b / a)).sum()), 3)


def drift(ref: pd.DataFrame, cur: pd.DataFrame, month_col: str, cols: dict, served: dict) -> dict:
    """served: backtest report of the quarterly policy, {month: {median_ratio, ...}}."""
    months, alerts = {}, []
    for m, g in cur.groupby(month_col):
        sv = served.get(str(m))
        if len(g) < MIN_N or sv is None or sv["n"] < MIN_N:
            continue
        row = {"n": sv["n"], "served_ratio": sv["median_ratio"], "medape": sv["medape"]}
        row["psi"] = {k: psi(ref[c], g[c], "cat" if c.endswith("_cat") else None) for k, c in cols.items()}
        months[str(m)] = row
        if abs(row["served_ratio"] - 1) > BIAS_ALERT:
            row["bias_flag"] = True
    for m in list(months)[-ALERT_MONTHS:]:
        row = months[m]
        if row.get("bias_flag"):
            alerts.append(f"{m} bias: actual/served {row['served_ratio']} "
                          f"(major input shifts: {[k for k, v in row['psi'].items() if v > PSI_MAJOR] or 'none'})")
    r = np.log([v["served_ratio"] for v in months.values()][-TREND_MONTHS:])
    trend = round(float(np.polyfit(np.arange(len(r)), r, 1)[0] * 100), 2) if len(r) >= 3 else 0.0
    if abs(trend) > TREND_ALERT:
        alerts.append(f"bias trend {trend:+} pp/month over the last {len(r)} months")
    history = [m for m in list(months)[:-ALERT_MONTHS] if months[m].get("bias_flag")]
    return {"months": months, "bias_trend_pp_per_month": trend, "alerts": alerts, "history": history}


def nyc() -> dict:
    s = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"],
                    usecols=["sale_date", "sale_price", "bldgclass", "borough", "apartment_number", "address",
                             "gross_square_feet", "year_built",
                             "latitude", "yearbuilt", "numfloors"])
    from api.city_meta import CITY_META
    served_types = {t["id"] for t in CITY_META["nyc"]["property_types"]}
    s = s[~(s.apartment_number.notna() | s.address.str.contains(",", na=False)) & s.latitude.notna()
          & (s.gross_square_feet > 0) & s.sale_price.between(100_000, 30_000_000) & s.yearbuilt.between(1800, 2026)
          & (s.numfloors > 0) & s.bldgclass.isin(served_types)]
    p = pd.read_csv(ROOT / "data/processed/nyc_oot_2026_preds_raw.csv", parse_dates=["sale_date"])
    cur = p.merge(s.drop_duplicates(["sale_date", "sale_price", "bldgclass", "borough"]),
                  on=["sale_date", "sale_price", "bldgclass", "borough"], how="inner")
    ref = s[s.sale_date.dt.year == 2025].copy()
    for d in (ref, cur):
        d["log_price"] = np.log(d.sale_price)
        d["log_sqft"] = np.log(d.gross_square_feet.where(d.gross_square_feet > 0))
        d["age"] = (d.sale_date.dt.year - d.year_built.where(d.year_built > 1800))
        d["borough_cat"] = d.borough.astype(str)
        d["family_cat"] = d.bldgclass.str[0]
        d["month"] = d.sale_date.dt.to_period("M")
    cols = {"price": "log_price", "size": "log_sqft", "age": "age", "borough": "borough_cat", "class": "family_cat"}
    served = backtest.nyc()["quarterly"]   # months from May 2026: the first quarterly refit needs Feb–Apr
    return {"reference": f"{len(ref)} building sales in 2025", **drift(ref, cur, "month", cols, served)}


def riyadh() -> dict:
    d = pd.read_csv(ROOT / "data/processed/riyadh_deals_pit_preds_raw.csv", parse_dates=["date"])
    d["log_psqm"], d["log_area"], d["type_cat"] = np.log(d.psqm), np.log(d.area), d.ptype
    top = d.district_ar.value_counts().index[:30]
    d["district_cat"] = d.district_ar.where(d.district_ar.isin(top), "other")
    d["month"] = d.date.dt.to_period("M")
    ref, cur = d[(d.date >= "2025-07-01") & (d.date < "2026-01-01")], d[d.date >= "2026-01-01"]
    cols = {"price_sqm": "log_psqm", "size": "log_area", "type": "type_cat", "district": "district_cat"}
    served = backtest.riyadh()["quarterly"]
    return {"reference": f"{len(ref)} deals in 2025 H2", **drift(ref, cur, "month", cols, served)}


def show(title, r):
    print(f"\n{title}  (input PSI vs {r['reference']}; > {PSI_MAJOR} = major shift, diagnostic only)")
    keys = list(next(iter(r["months"].values()))["psi"])
    print(f"  {'month':9}{'n':>6}{'MedAPE':>8}{'act/srv':>9}" + "".join(f"{k:>10}" for k in keys))
    for m, v in r["months"].items():
        print(f"  {m:9}{v['n']:>6}{v['medape']:>7.1f}%{v['served_ratio']:>9.3f}" + "".join(f"{v['psi'][k]:>10.3f}" for k in keys))
    print(f"  bias trend {r['bias_trend_pp_per_month']:+.2f} pp/month · alerts (last {ALERT_MONTHS} months): "
          f"{r['alerts'] or 'none'} · earlier months over ±{BIAS_ALERT:.0%}: {r['history'] or 'none'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {"nyc_buildings": nyc(), "riyadh_deals": riyadh()}
    show("NYC buildings", out["nyc_buildings"])
    show("Riyadh deals", out["riyadh_deals"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str))
    sys.exit(1 if any(v["alerts"] for v in out.values()) else 0)


if __name__ == "__main__":
    main()
