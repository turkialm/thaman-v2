"""
Walk-forward backtest of the serving fits, both cities (Phase 4, learning engine).

    python scripts/monitoring/backtest.py [--json out.json]

The models are frozen; what learns from new sales are the serving fits (NYC borough×class market
calibration, Riyadh size adjustment, both cities' Mondrian ranges). This replays them month by month:
every test month is scored with fits that saw ONLY sales before that month (`walk_forward` asserts it),
under three refit policies:

  raw        no serving fits (model as trained; ranges still walk-forward so coverage is comparable)
  quarterly  refit at the start of Feb / May / Aug / Nov (the refresh routine's cadence)
  monthly    refit at the start of every month

Inputs: NYC nyc_oot_2026_preds_raw.csv (v22 serving scores, trained to Jan 2026); Riyadh
riyadh_deals_pit_preds_raw.csv (v14, trained to 2025; POINT-IN-TIME scores, i.e. lag map built from
earlier quarters only, ← scripts/serving_fits/score_riyadh_deals_pit.py; ledger L-19). Only 2026 deals
are Riyadh test months; bulk batches counted once + IAAO trim (fit_conformal_riyadh.market_deals).
Per month and overall: MedAPE, median ratio (actual/pred bias), 80% range coverage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
from models.conformal import fit_mondrian  # noqa: E402

ALPHA, RHO, K = 0.2, 0.85, 10.0
REFRESH_MONTHS = (2, 5, 8, 11)
POLICIES = ("raw", "quarterly", "monthly")


def last_refit(month: pd.Period, policy: str) -> pd.Timestamp:
    """Cut-off of the fits in use during `month`: data strictly before this date."""
    if policy == "monthly":
        return month.start_time
    m = month
    while m.month not in REFRESH_MONTHS:
        m -= 1
    return m.start_time


def walk_forward(df, date_col, months, policy, fit, apply):
    """Score each month with fits on data strictly before its policy cut-off."""
    out, cache = [], {}
    for month in months:
        cut = last_refit(month, policy)
        hist, test = df[df[date_col] < cut], df[df[date_col].dt.to_period("M") == month].copy()
        assert len(test) == 0 or hist[date_col].max() < test[date_col].min(), "leak: fit saw the test month"
        if cut not in cache:
            cache[cut] = fit(hist)
        test["month"] = str(month)
        out.append(apply(test, cache[cut]))
    return pd.concat(out)


def ranges_fit(hist, group, fallback):
    t = fit_mondrian(hist.score, hist[group], hist.age, ALPHA, RHO, fallback=fallback)
    return lambda g: next(t[k] for k in (g, fallback(g), "__all__") if k in t and np.isfinite(t[k]))


def summary(d, y, p) -> dict:
    r = d[y] / d[p]
    return {"n": int(len(d)), "medape": round(float(np.median(np.abs(d[p] / d[y] - 1)) * 100), 2),
            "median_ratio": round(float(np.median(r)), 3), "coverage": round(float(d.inside.mean() * 100), 1)}


def report(scored: dict, y, p) -> dict:
    return {pol: {"ALL": summary(d, y, p), **{m: summary(g, y, p) for m, g in d.groupby("month")}}
            for pol, d in scored.items()}


# ── NYC buildings ─────────────────────────────────────────────────────────
def nyc_data():
    p = pd.read_csv(ROOT / "data/processed/nyc_oot_2026_preds_raw.csv", parse_dates=["sale_date"])
    s = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"],
                    usecols=["sale_date", "sale_price", "bldgclass", "borough", "apartment_number", "address"])
    m = p.merge(s.drop_duplicates(["sale_date", "sale_price", "bldgclass", "borough"]),
                on=["sale_date", "sale_price", "bldgclass", "borough"], how="left")
    m = m[~(m.apartment_number.notna() | m.address.str.contains(",", na=False))].copy()   # buildings only
    m["r"] = np.log(m.sale_price / m.pred)
    m["age"] = m.sale_date.dt.year * 12 + m.sale_date.dt.month
    return m


def nyc(months=None) -> dict:
    import fit_nyc_market_calibration as C
    m = nyc_data()
    months = months or list(pd.period_range("2026-05", m.sale_date.max(), freq="M"))

    def prep(d, off):
        d = d.copy()
        d["cal"] = d.pred * np.exp(C.keys(d).map(off).fillna(0.0)) if off is not None else d.pred
        d["score"] = np.abs(np.log(d.sale_price / d.cal))
        d["group"] = d.borough.astype(str) + "|" + pd.cut(d.cal, [0, 750_000, 1_500_000, 3_000_000, np.inf],
                                                         labels=["a", "b", "c", "d"], right=False).astype(str)
        return d

    scored = {}
    for pol in POLICIES:
        def fit(hist, pol=pol):
            off = None if pol == "raw" else C.offsets(hist, K)
            return off, ranges_fit(prep(hist, off), "group", lambda g: g.split("|")[0])

        def apply(test, fitted):
            off, look = fitted
            t = prep(test, off)
            t["inside"] = t.score <= t.group.map(look)
            return t
        scored[pol] = walk_forward(m, "sale_date", months, "quarterly" if pol == "raw" else pol, fit, apply)
    return report(scored, "sale_price", "cal")


# ── Riyadh deals ──────────────────────────────────────────────────────────
RIYADH_PIT = ROOT / "data/processed/riyadh_moj_pit_preds_raw.csv"   # MOJ open deeds (v17; v16 used Suhail deals)


def read_pit(path=RIYADH_PIT):
    """Point-in-time MOJ deed scores (score_riyadh_deals_pit.py), deeds the app places in their own district."""
    d = pd.read_csv(path, parse_dates=["date"], encoding="utf-8-sig")
    return d[d.district_ok].reset_index(drop=True)


def riyadh_data(path=RIYADH_PIT):
    from fit_conformal_riyadh import all_deeds, market_deals, prior_dispersion
    p = prior_dispersion(market_deals(read_pit(path)), all_deeds())   # bulk once (L-23); every deed (L-45)
    p["age"] = p.date.dt.year * 12 + p.date.dt.month
    return p


def riyadh(months=None, path=RIYADH_PIT) -> dict:
    import fit_riyadh_size_adjustment as A
    from fit_conformal_riyadh import disp_cuts, disp_groups, fit_ranges
    p = riyadh_data(path)
    raw = read_pit(path)                                     # the served size fit uses all deals (bulk included)
    months = months or list(pd.period_range("2026-01", p.date.max(), freq="M"))

    def prep(d, par, cuts):
        d = d.copy()
        d["adj"] = A.apply(d, par) if par is not None else d.pred_psqm
        d["score"] = np.abs(np.log(d.psqm / d.adj))
        d["group"] = disp_groups(d, cuts)                    # served groups (L-46), cut points from the history
        return d

    scored = {}
    for pol in POLICIES:
        def fit(hist, pol=pol):
            par = None if pol == "raw" else A.fit(raw[raw.date <= hist.date.max()])
            cuts = disp_cuts(hist)
            h = prep(hist, par, cuts)
            t = fit_ranges(h.score, h.group, h.age, ALPHA, RHO)
            return par, cuts, lambda g, t=t: next(t[k] for k in (g, g.split("|")[0], "__all__") if k in t and np.isfinite(t[k]))

        def apply(test, fitted):
            par, cuts, look = fitted
            t = prep(test, par, cuts)
            t["inside"] = t.score <= t.group.map(look)
            return t
        scored[pol] = walk_forward(p, "date", months, "quarterly" if pol == "raw" else pol, fit, apply)
    return report(scored, "psqm", "adj")


def show(title, rep):
    months = [k for k in rep["raw"] if k != "ALL"]
    print(f"\n{title}  (MedAPE % / actual÷pred / 80% coverage %)")
    print(f"  {'month':9}" + "".join(f"{pol:>24}" for pol in POLICIES))
    for k in months + ["ALL"]:
        cells = [rep[pol][k] for pol in POLICIES]
        print(f"  {k:9}" + "".join(f"{c['medape']:>9.1f} {c['median_ratio']:>5.2f} {c['coverage']:>6.1f}  " for c in cells)
              + f" n={cells[0]['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--riyadh-scores", default=str(RIYADH_PIT), help="deal scores file (default point-in-time)")
    a = ap.parse_args()
    out = {"nyc_buildings": nyc(), "riyadh_deals": riyadh(path=Path(a.riyadh_scores))}
    show("NYC buildings, walk-forward", out["nyc_buildings"])
    show("Riyadh deals (SAR/m²), walk-forward", out["riyadh_deals"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
