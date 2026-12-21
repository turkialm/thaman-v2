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
Groups: property type x predicted-price tier (known at serving time), recency-weighted (rho per month).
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
    p["group"] = p.ptype + "|" + p.pred_psqm.map(tier)
    p["age"] = p.date.dt.year * 12 + p.date.dt.month
    ape = (p.pred_psqm / p.psqm - 1).abs()
    print(f"{len(p)} deals | MedAPE {ape.median():.1%} | by type "
          + str(p.assign(a=ape).groupby("ptype").a.median().round(3).to_dict()))

    cal, test = p[p.date < a.split], p[p.date >= a.split]
    fb = lambda g: g.split("|")[0]
    look = lambda t, g: next(t[k] for k in (g, g.split("|")[0], "__all__") if k in t and np.isfinite(t[k]))
    ev = {}
    for name, rho, grp in [("global", None, False), ("mondrian_type_tier", None, True),
                           ("mondrian_type_tier_recency", a.rho, True), ("served: recency + plot level", a.rho, "served")]:
        t = (fit_ranges(cal.score, cal.group, cal.age, a.alpha, rho) if grp == "served" else
             fit_mondrian(cal.score, cal.group if grp else np.full(len(cal), "__all__"), cal.age, a.alpha, rho,
                          fallback=fb if grp else None))
        q = test.group.map(lambda g: look(t, g)) if grp else pd.Series(t["__all__"], index=test.index)  # noqa: B023 (map runs in this iteration)
        cov = float((test.score <= q).mean())
        by = test.assign(c=test.score <= q).groupby("ptype").c.mean().round(3).to_dict()
        ev[name] = {"coverage": round(cov, 4), "median_half_width_pct": round(float(np.expm1(q).median() * 100), 1)}
        print(f"{name:28} calib <{a.split} → test after ({len(test)}): coverage {cov:.1%} (target {1 - a.alpha:.0%}), "
              f"median ±{ev[name]['median_half_width_pct']}%, by type {by}")

    table = fit_ranges(p.score, p.group, p.age, a.alpha, a.rho)
    doc = {"alpha": a.alpha, "level": 1 - a.alpha, "method": "mondrian split conformal, recency-weighted",
           "score": "|log y - log yhat| on every individual MOJ deed, IQR outliers included (L-45)", "source": "MOJ open data sale deeds (open.data.gov.sa)", "groups": "property type | predicted-price tier",
           "group_sep": "|", "tiers": [list(t) for t in TIERS], "rho_per_month": a.rho,
           "alpha_by_type": ALPHA_BY_TYPE,
           "calibration_rows": int(len(p)), "calibration_period": [str(p.date.min().date()), str(p.date.max().date())],
           "deal_medape_pct": round(float(ape.median() * 100), 2),
           "temporal_check": {"calibrate_before": a.split, "test_rows": int(len(test)), **ev},
           "quantiles": {k: round(float(v), 5) for k, v in table.items()}, "fitted": date.today().isoformat()}
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}: " + ", ".join(f"{k} ±{np.expm1(v):.0%}" for k, v in doc["quantiles"].items()))


if __name__ == "__main__":
    main()
