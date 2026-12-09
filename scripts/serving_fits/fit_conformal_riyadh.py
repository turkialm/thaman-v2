"""
fit_conformal_riyadh.py
=======================
Fits the Riyadh prediction range (models/conformal.py) on *individual* deals, run through the real
serving pipeline (POST /predict/riyadh), and writes data/processed/conformal_riyadh.json.

A user's property is one deal, not a district median, so the range is calibrated on deal-level
residuals. Source: Suhail residential transactions (Riyadh city, Jul 2025 onward; v13 trained on
≤2024), each placed at its district's polygon point. SHAP is stubbed (price unaffected).

Non-market deeds (family transfers, partial shares) are trimmed IAAO-style (Standard on Ratio
Studies: 1.5×IQR Tukey fences) on log(deal / its own district×type×half-year median), cells with
≥5 deals; about 8% of deals. The range therefore describes arm's-length market sales.

Groups: property type × predicted-price tier (known at serving time).
Checked 2026-12-09 (bar: >= 5 points narrower at ~80% coverage, Apr/Jul splits): type|size band
+-64/72%, type|tier|size +-55/60% (vs current +-57/60%), type only +-59/73% -> current kept. Stronger
recency (rho 0.7/0.5) loses coverage. Per type, plots are under-covered (72%) and apartments over (90%):
plot errors jumped in 2026 Q4 (median |log err| 0.15 -> 0.21) while apartment errors fell -- market
drift that older deals can't anticipate; the quarterly refresh (fresh district lags) is the fix.
Q4 2026 plots, decomposed: no bias (-1.3%), scatter up (0.147 -> 0.228) from a few big districts
(Al-Janadriyah -21%, 81 deals; Taybah +23%). District x type residual offsets (last 12 months, shrunk
n/(n+k)) made ALL types worse (20.7 -> 22.0% etc.). Plots only, k=10: 15.7->15.5, 18.3->17.4,
22.2->21.5% on the Apr/Jul/Sep splits -- small, k picked on these splits, and the input preds carry a
size fit that saw the test period -> not adopted; recheck on post-refresh data (Feb 2027).
Honest check: calibrate on deals before --split, test on later deals. The production table is then
fitted on all deals (newest data matters most under drift; recency weights).

  python scripts/serving_fits/fit_conformal_riyadh.py [--n-per-type 2500] [--alpha 0.2] [--rho 0.85] [--reuse]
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

SUHAIL = ROOT / "data/raw/suhail_riyadh_tx_combined.csv"          # canonical, kept by quarterly_refresh_riyadh.py
if not SUHAIL.exists():
    SUHAIL = ROOT / "data/new_data_2026-12-09/riyadh/suhail_riyadh_tx_combined_2025-06_2026-12.csv"
POLYS = ROOT / "data/processed/riyadh_district_polygons.geojson"
PREDS = ROOT / "data/processed/riyadh_deals_serving_preds.csv"
OUT = ROOT / "data/processed/conformal_riyadh.json"
TYPE_MAP = {"قطعة أرض": "residential_plot", "أرض فضاء": "residential_plot", "شقة": "apartment",
            "شقة سكني": "apartment", "مبنى سكني": "building", "فيلا": "villa"}
TIERS = [(0, 3000, "lt3k"), (3000, 6000, "3k-6k"), (6000, None, "gt6k")]


def tier(psqm):
    return next(n for lo, hi, n in TIERS if psqm >= lo and (hi is None or psqm < hi))


def run_predictions(n_per_type):
    from fastapi.testclient import TestClient
    from shapely.geometry import shape
    import api.main as M
    from api.riyadh_market import norm_district

    cent = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point()
            for f in json.loads(POLYS.read_text(encoding="utf-8"))["features"]}
    s = pd.read_csv(SUHAIL, low_memory=False)
    s["area"] = s.price_sar / s.psqm
    s["ptype"] = s.property_type.map(TYPE_MAP)
    s["dk"] = s.district_ar.map(norm_district)
    s = s[(s.province_name == "الرياض") & (s.land_use == "سكني") & (s.date >= "2025-07-01") & s.ptype.notna()
          & s.dk.isin(cent) & s.psqm.between(300, 60_000) & (s.area > 50)]
    s = pd.concat([g.sample(min(len(g), n_per_type), random_state=42) for _, g in s.groupby("ptype")])
    with TestClient(M.app) as c:
        class _NoShap:
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        M._scorer._riyadh_shap_explainer = _NoShap()
        preds = [c.post("/predict/riyadh", json={"latitude": cent[r.dk].y, "longitude": cent[r.dk].x,
                                                 "property_type": r.ptype, "area_sqm": float(r.area)}).json()
                 .get("predicted_price_sqm") for r in s.itertuples()]
    s["pred_psqm"] = preds
    out = s[["date", "district_ar", "ptype", "area", "psqm", "pred_psqm"]].dropna()
    out.to_csv(PREDS, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-type", type=int, default=2500)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=0.85)
    ap.add_argument("--split", default="2026-07-01")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    p = pd.read_csv(PREDS) if a.reuse and PREDS.exists() else run_predictions(a.n_per_type)
    p["date"] = pd.to_datetime(p.date)
    half = p.date.dt.year * 2 + (p.date.dt.month > 6)
    cell = p.groupby([p.district_ar, p.ptype, half]).psqm
    rel, big = np.log(p.psqm / cell.transform("median")), cell.transform("size") >= 5
    q1, q3 = rel[big].quantile([0.25, 0.75])
    keep = ~big | rel.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    print(f"IAAO trim: dropped {int((~keep).sum())} of {len(p)} deals as non-market outliers")
    p = p[keep].copy()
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
                           ("mondrian_type_tier_recency", a.rho, True)]:
        t = fit_mondrian(cal.score, cal.group if grp else np.full(len(cal), "__all__"), cal.age, a.alpha, rho,
                         fallback=fb if grp else None)
        q = test.group.map(lambda g: look(t, g)) if grp else pd.Series(t["__all__"], index=test.index)  # noqa: B023 (map runs in this iteration)
        cov = float((test.score <= q).mean())
        by = test.assign(c=test.score <= q).groupby("ptype").c.mean().round(3).to_dict()
        ev[name] = {"coverage": round(cov, 4), "median_half_width_pct": round(float(np.expm1(q).median() * 100), 1)}
        print(f"{name:28} calib <{a.split} → test after ({len(test)}): coverage {cov:.1%} (target {1 - a.alpha:.0%}), "
              f"median ±{ev[name]['median_half_width_pct']}%, by type {by}")

    table = fit_mondrian(p.score, p.group, p.age, a.alpha, a.rho, fallback=fb)
    doc = {"alpha": a.alpha, "level": 1 - a.alpha, "method": "mondrian split conformal, recency-weighted",
           "score": "|log y - log yhat| on individual deals (IAAO 1.5xIQR non-market trim)", "groups": "property type | predicted-price tier",
           "group_sep": "|", "tiers": [list(t) for t in TIERS], "rho_per_month": a.rho,
           "calibration_rows": int(len(p)), "calibration_period": [str(p.date.min().date()), str(p.date.max().date())],
           "deal_medape_pct": round(float(ape.median() * 100), 2),
           "temporal_check": {"calibrate_before": a.split, "test_rows": int(len(test)), **ev},
           "quantiles": {k: round(float(v), 5) for k, v in table.items()}, "fitted": date.today().isoformat()}
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}: " + ", ".join(f"{k} ±{np.expm1(v):.0%}" for k, v in doc["quantiles"].items()))


if __name__ == "__main__":
    main()
