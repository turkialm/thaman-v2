"""
fit_conformal_riyadh.py
=======================
Fits the Riyadh prediction range (models/conformal.py) on *individual* deals, run through the real
serving pipeline (POST /predict/riyadh), and writes data/processed/conformal_riyadh.json.

A user's property is one deal, not a district median, so the range is calibrated on deal-level
residuals. v17 (2026-12-18): source = MOJ open deeds only (the v13-v16 tables used Suhail deals, whose terms
forbid using its data): data/processed/riyadh_moj_pit_preds_raw.csv (score_riyadh_deals_pit.py, point-in-time
raw scores, each deed at its district's point, district_ok only) x the served size adjustment, 2026 Q1 on
(quarters v17 never trained on). MOJ has no type: < 250 m2 = apartment, else residential plot (villas
mixed in). Villas and buildings have no typed deeds: their groups fall back to all deeds (__all__).

Bulk batches are already one deal (clean_moj_deeds.py, L-23). Every deed counts, the cleaner's IQR outliers too
(L-45): the IAAO trim this script used (1.5xIQR on log(deal / its district x type x half-year median)) took its
fences from the deals being checked, so it dropped them by their own price; `market_deals(iqr_trim=True)` keeps it.
Groups (L-46): property type x the district's own price dispersion over the 4 quarters before the deed
(IQR of log SAR/m2 of every MOJ deed of that district and type, outliers included), cut at the type's tertiles;
fewer than DISP_MIN_N earlier deeds = "nohist"; a deed whose district-type lag is stale or missing (L-30/31)
goes to "stale" instead (calibrated on those deeds; no extra stale factor at serving). Known at serving time (table `district_dispersion` in the
output, the latest 4 quarters of deeds). Recency-weighted (rho per month). The v17 price tiers split real error
for plots only, and every Riyadh range then read "low"; the district's dispersion splits it for both types
(Q2 2026 out of time: apartments in calm districts ±39%, wide ones ±140%).
Honest check: calibrate on deeds before --split (2026 Q1), test on later ones (2026 Q2). The production
table is then fitted on all of them. The v16 per-type alphas (plots 85%, apartments 75%) were tuned on
Suhail deals; v17 starts at --alpha for every type (recheck once more open deeds exist).

  python scripts/serving_fits/fit_conformal_riyadh.py [--alpha 0.2] [--rho 0.85] [--rescore]
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.conformal import fit_mondrian  # noqa: E402

OUT = ROOT / "data/processed/conformal_riyadh.json"
TIERS = [(0, 3000, "lt3k"), (3000, 6000, "3k-6k"), (6000, None, "gt6k")]


def tier(psqm):
    return next(n for lo, hi, n in TIERS if psqm >= lo and (hi is None or psqm < hi))


BULK_KEY = ["date", "district_ar", "ptype", "psqm"]
DEEDS = [ROOT / "data/processed/riyadh_moj_deeds.csv", ROOT / "data/processed/riyadh_moj_deeds_iqr_outliers.csv"]
DISP_QUARTERS, DISP_MIN_N, DISP_K = 4, 5, 3
DISP_TYPES = ("apartment", "residential_plot")


def _qi(q):
    return (np.asarray(q) // 10) * 4 + np.asarray(q) % 10


def all_deeds() -> pd.DataFrame:
    """Every cleaned MOJ deed, the IQR outliers too (L-45), typed by the < 250 m2 rule the PIT scores use."""
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in DEEDS if f.exists()], ignore_index=True)
    d["ptype"] = np.where(d.area_sqm < 250, "apartment", "residential_plot")
    return d.assign(lp=np.log(d.psqm), qi=_qi(d.q))


def dispersion(d: pd.DataFrame, before_qi: int) -> dict:
    """district|type -> [n deeds, IQR of log SAR/m2] over the DISP_QUARTERS quarters before `before_qi`."""
    x = d[(d.qi < before_qi) & (d.qi >= before_qi - DISP_QUARTERS)]
    g = x.groupby(["district_ar", "ptype"]).lp
    st = pd.DataFrame({"n": g.size(), "iqr": g.quantile(0.75) - g.quantile(0.25)})
    return {f"{a}|{b}": [int(v.n), round(float(v.iqr), 5)] for (a, b), v in st.iterrows()}


def prior_dispersion(p: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """Each deed's district dispersion from earlier quarters only (point in time)."""
    p = p.copy()
    n, iqr = np.zeros(len(p), int), np.full(len(p), np.nan)
    for q in sorted(p.q.unique()):
        tab, m = dispersion(d, int(_qi(q))), (p.q == q).values
        cells = [tab.get(f"{a}|{b}") for a, b in zip(p.district_ar[m], p.ptype[m])]
        n[m] = [c[0] if c else 0 for c in cells]
        iqr[m] = [c[1] if c else np.nan for c in cells]
    return p.assign(disp_n=n, disp_iqr=iqr)


def disp_cuts(p: pd.DataFrame) -> dict:
    """Tertile cut points of the district dispersion per type (deeds with >= DISP_MIN_N earlier deeds)."""
    return {t: [round(float(c), 5) for c in p[(p.ptype == t) & (p.disp_n >= DISP_MIN_N)].disp_iqr
                .quantile(np.arange(1, DISP_K) / DISP_K)] for t in DISP_TYPES}


def disp_bucket(n, iqr, cuts) -> str:
    """'nohist' below DISP_MIN_N earlier deeds, else d0 (calm) .. d{K-1} (wide). Shared with api/main.py."""
    if not n or n < DISP_MIN_N or iqr is None or not np.isfinite(iqr):
        return "nohist"
    return f"d{int(np.searchsorted(cuts, iqr, side='right'))}"


def is_stale(p: pd.DataFrame) -> pd.Series:
    """The point-in-time score carried the stale / missing district-type lag warning (L-30, L-31)."""
    return p.warnings.fillna("").str.contains("RIYADH_STALE_DISTRICT|RIYADH_NO_DISTRICT_TYPE")


def disp_groups(p: pd.DataFrame, cuts: dict) -> pd.Series:
    """Stale-lag deeds form their own group per type (calibrated directly, so serving applies no stale factor to
    them); the rest go by district dispersion."""
    st = is_stale(p)
    return pd.Series([f"{t}|stale" if s and t in cuts else f"{t}|{disp_bucket(n, i, cuts[t])}" if t in cuts
                      else f"{t}|nohist" for t, n, i, s in zip(p.ptype, p.disp_n, p.disp_iqr, st)], index=p.index)
ALPHA_BY_TYPE: dict = {}


def fit_ranges(score, group, age, alpha=0.2, rho=0.85):
    """Mondrian table (group -> log half-width), ALPHA_BY_TYPE applied to that type's keys."""
    fb = lambda g: g.split("|")[0]  # noqa: E731
    t = fit_mondrian(score, group, age, alpha, rho, fallback=fb)
    for typ, a_t in ALPHA_BY_TYPE.items():
        tt = fit_mondrian(score, group, age, a_t, rho, fallback=fb)
        t.update({k: v for k, v in tt.items() if k == typ or k.startswith(typ + "|")})
    return t


def market_deals(p: pd.DataFrame, iqr_trim: bool = False) -> pd.DataFrame:
    """Arm's-length market sales, each counted once: bulk batches (identical date, district, type and
    SAR/m²) collapsed to one deal (ledger L-23). The IAAO 1.5×IQR trim is off by default since L-45: its cells
    include the deals being checked, so it drops them by their own price, and a real request is never trimmed."""
    p = p.drop_duplicates(BULK_KEY).copy()
    if not iqr_trim:
        return p
    half = p.date.dt.year * 2 + (p.date.dt.month > 6)
    cell = p.groupby([p.district_ar, p.ptype, half]).psqm
    rel, big = np.log(p.psqm / cell.transform("median")), cell.transform("size") >= 5
    q1, q3 = rel[big].quantile([0.25, 0.75])
    return p[~big | rel.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=0.85)
    ap.add_argument("--split", default="2026-04-01")
    ap.add_argument("--rescore", action="store_true", help="re-run score_riyadh_deals_pit.py first")
    a = ap.parse_args()
    import fit_riyadh_size_adjustment as A
    import score_riyadh_deals_pit as PIT
    if a.rescore or not PIT.OUT.exists():
        PIT.main()                                         # point-in-time raw scores of the MOJ deeds
    p = A.load()                                           # district_ok, 2026 Q1 on
    size = json.loads((ROOT / "data/processed/riyadh_size_adjustment.json").read_text(encoding="utf-8"))["types"]
    p["pred_psqm"] = A.apply(p, size)                      # as served: raw score × size adjustment
    n0 = len(p)
    p = market_deals(p)
    print(f"bulk collapse (no IQR trim, L-45): kept {len(p)} of {n0} deals")
    p["score"] = np.abs(np.log(p.psqm) - np.log(p.pred_psqm))
    deeds = all_deeds()
    p = prior_dispersion(p, deeds)
    p["age"] = p.date.dt.year * 12 + p.date.dt.month
    ape = (p.pred_psqm / p.psqm - 1).abs()
    print(f"{len(p)} deals | MedAPE {ape.median():.1%} | by type "
          + str(p.assign(a=ape).groupby("ptype").a.median().round(3).to_dict()))

    cal, test = p[p.date < a.split].copy(), p[p.date >= a.split].copy()
    cuts_cal = disp_cuts(cal)                               # honest check: cut points from the calibration deeds only
    cal["tgroup"], test["tgroup"] = cal.ptype + "|" + cal.pred_psqm.map(tier), test.ptype + "|" + test.pred_psqm.map(tier)
    cal["group"], test["group"] = disp_groups(cal, cuts_cal), disp_groups(test, cuts_cal)
    look = lambda t, g: next(t[k] for k in (g, g.split("|")[0], "__all__") if k in t and np.isfinite(t[k]))
    ev = {}
    for name, rho, grp in [("global", None, False), ("mondrian_type_tier_recency", a.rho, "tgroup"),
                           ("mondrian_type_dispersion_recency", a.rho, "group")]:
        t = (fit_ranges(cal.score, cal[grp], cal.age, a.alpha, rho) if grp else
             fit_mondrian(cal.score, np.full(len(cal), "__all__"), cal.age, a.alpha, rho))
        q = test[grp].map(lambda g: look(t, g)) if grp else pd.Series(t["__all__"], index=test.index)  # noqa: B023 (map runs in this iteration)
        cov = float((test.score <= q).mean())
        by = test.assign(c=test.score <= q).groupby("ptype").c.mean().round(3).to_dict()
        lw = 2 * np.sinh(q)                                  # the width the confidence label reads
        lab = np.where(lw < 0.61, "high", np.where(lw < 1.05, "medium", "low"))
        ev[name] = {"coverage": round(cov, 4), "median_half_width_pct": round(float(np.expm1(q).median() * 100), 1),
                    "by_type": {k: {"coverage": round(float(v.c.mean()), 4),
                                    "median_half_width_pct": round(float(np.expm1(v.q).median() * 100), 1)}
                                for k, v in test.assign(c=test.score <= q, q=q).groupby("ptype")},
                    "labels": {f"{k[0]}|{k[1]}": {"n": int(len(v)), "coverage": round(float(v.c.mean()), 4),
                                                  "medape_pct": round(float(v.ape.median() * 100), 1)}
                               for k, v in test.assign(c=test.score <= q, lab=lab, ape=ape[test.index])
                               .groupby(["ptype", "lab"])}}
        print(f"{name:28} calib <{a.split} → test after ({len(test)}): coverage {cov:.1%} (target {1 - a.alpha:.0%}), "
              f"median ±{ev[name]['median_half_width_pct']}%, by type {by}")

    cuts = disp_cuts(p)
    p["group"] = disp_groups(p, cuts)
    table = fit_ranges(p.score, p.group, p.age, a.alpha, a.rho)
    last = int(deeds.qi.max())
    serve = dispersion(deeds, last + 1)                     # what a request (after the last deed quarter) sees
    doc = {"alpha": a.alpha, "level": 1 - a.alpha, "method": "mondrian split conformal, recency-weighted",
           "score": "|log y - log yhat| on every individual MOJ deed, IQR outliers included (L-45)", "source": "MOJ open data sale deeds (open.data.gov.sa)", "groups": "property type | district price dispersion bucket (L-46); villas and buildings: all deeds",
           "group_sep": "|", "tiers": [list(t) for t in TIERS], "rho_per_month": a.rho,
           "alpha_by_type": ALPHA_BY_TYPE,
           "district_dispersion": {"what": "IQR of log SAR/m2 of the district's MOJ deeds of that type, last quarters",
                                   "quarters": DISP_QUARTERS, "min_n": DISP_MIN_N, "cuts": cuts,
                                   "through_quarter": int(deeds.q.max()), "cells": serve},
           "calibration_rows": int(len(p)), "calibration_period": [str(p.date.min().date()), str(p.date.max().date())],
           "deal_medape_pct": round(float(ape.median() * 100), 2),
           "temporal_check": {"calibrate_before": a.split, "test_rows": int(len(test)), **ev},
           "quantiles": {k: round(float(v), 5) for k, v in table.items()}, "fitted": date.today().isoformat()}
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}: " + ", ".join(f"{k} ±{np.expm1(v):.0%}" for k, v in doc["quantiles"].items()))


if __name__ == "__main__":
    main()
