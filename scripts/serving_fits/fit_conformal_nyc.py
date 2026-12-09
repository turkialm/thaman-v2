"""
fit_conformal_nyc.py
====================
Out-of-time evaluation of the frozen NYC model + conformal interval fit.

The NYC model (v22) was trained before 2026; the Feb–Oct 2026 rolling sales added on 2026-12-09
were never seen. Each sale goes through the real API feature pipeline (POST /predict), so the
residuals are exactly what users get. SHAP is stubbed out during the run (it does not change
the price). Writes:
  data/processed/nyc_oot_2026_preds.csv   (one row per evaluated sale)
  data/processed/conformal_nyc.json       (borough × price-tier quantiles, models/conformal.py)

  python scripts/serving_fits/fit_conformal_nyc.py [--n 8000] [--alpha 0.2] [--rho 0.85]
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

SALES = ROOT / "data/raw/sales_geocoded.csv"
PREDS = ROOT / "data/processed/nyc_oot_2026_preds.csv"
OUT = ROOT / "data/processed/conformal_nyc.json"
TIERS = [(0, 750_000, "lt750k"), (750_000, 1_500_000, "750k-1.5m"), (1_500_000, 3_000_000, "1.5m-3m"), (3_000_000, np.inf, "gt3m")]


def tier(p):
    return next(name for lo, hi, name in TIERS if lo <= p < hi)


RAW = ROOT / "data/processed/nyc_oot_2026_preds_raw.csv"


def run_predictions(n, since="2026-02-01", raw=False):
    from fastapi.testclient import TestClient
    import api.main as M

    d = pd.read_csv(SALES, low_memory=False, parse_dates=["sale_date"])
    d = d[(d.sale_date >= since) & d.latitude.notna() & (d.gross_square_feet > 0) & d.bldgclass.notna()
          & d.sale_price.between(100_000, 30_000_000) & d.yearbuilt.between(1800, 2026) & (d.numfloors > 0)]
    with TestClient(M.app) as c:
        types = {t["id"] for t in c.get("/api/nyc/meta").json()["property_types"]}
        d = d[d.bldgclass.isin(types)]
        d = d.sample(n=min(n, len(d)), random_state=42).sort_values("sale_date")
        sc = next(v for v in vars(M).values() if type(v).__name__ == "ThamanScorer")

        class _NoShap:          # price is unaffected; skip the 150 ms attribution per row
            def explain_row(self, x):
                return np.zeros(x.shape[1]), 0.0
        sc._nyc_shap_explainer = _NoShap()
        rows = []
        for r in d.itertuples():
            body = {"latitude": r.latitude, "longitude": r.longitude, "gross_square_feet": float(r.gross_square_feet),
                    "building_age": int(2026 - r.yearbuilt), "bldgclass": r.bldgclass, "borough": int(r.borough),
                    "numfloors": float(r.numfloors), "residential_units": int(max(r.residential_units or 0, 0))}
            j = c.post("/predict", json=body).json()
            if "predicted_price" in j:
                f = float(j.get("market_calibration") or 1.0) if raw else 1.0   # raw = before calibration
                rows.append({"sale_date": r.sale_date.date(), "borough": int(r.borough), "bldgclass": r.bldgclass,
                             "sale_price": r.sale_price, "pred": round(j["predicted_price"] / f),
                             "low": round(j["confidence_low"] / f), "high": round(j["confidence_high"] / f)})
    out = pd.DataFrame(rows)
    out.to_csv(RAW if raw else PREDS, index=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=0.85)
    ap.add_argument("--reuse", action="store_true", help="reuse nyc_oot_2026_preds.csv")
    ap.add_argument("--since", default="2026-02-01", help="score sales on/after this date")
    ap.add_argument("--raw", action="store_true",
                    help="write nyc_oot_2026_preds_raw.csv (scores before market calibration, the input of "
                         "fit_nyc_market_calibration.py) and stop")
    a = ap.parse_args()
    if a.raw:
        p = run_predictions(a.n, a.since, raw=True)
        print(f"wrote {RAW.name}: {len(p)} raw scores since {a.since}")
        return
    p = pd.read_csv(PREDS, parse_dates=["sale_date"]) if a.reuse and PREDS.exists() else run_predictions(a.n, a.since)
    p["sale_date"] = pd.to_datetime(p.sale_date)
    p["score"] = np.abs(np.log(p.sale_price) - np.log(p.pred))
    p["group"] = p.borough.astype(str) + "|" + p.pred.map(tier)
    p["age"] = p.sale_date.dt.year * 12 + p.sale_date.dt.month       # month index
    ape = (p.pred / p.sale_price - 1).abs()
    cur = ((p.sale_price >= p.low) & (p.sale_price <= p.high)).mean()
    print(f"{len(p)} unseen 2026 sales | MedAPE {ape.median():.2%} | current band coverage {cur:.1%} "
          f"(median ±{((p.high - p.pred) / p.pred).median():.1%})")

    cut = p.sale_date.quantile(0.55)
    cal, test = p[p.sale_date <= cut], p[p.sale_date > cut]
    fb = lambda g: g.split("|")[0]
    look = lambda t, g: next(t[k] for k in (g, g.split("|")[0], "__all__") if k in t and np.isfinite(t[k]))
    ev = {"current_band": {"coverage": round(float(cur), 4)}}
    for name, rho, grp in [("global", None, False), ("mondrian_borough_tier", None, True),
                           ("mondrian_borough_tier_recency", a.rho, True)]:
        t = fit_mondrian(cal.score, cal.group if grp else np.full(len(cal), "__all__"), cal.age, a.alpha, rho,
                         fallback=fb if grp else None)
        q = test.group.map(lambda g: look(t, g)) if grp else pd.Series(t["__all__"], index=test.index)  # noqa: B023 (map runs in this iteration)
        cov = float((test.score <= q).mean())
        by = test.assign(c=test.score <= q).groupby("borough").c.mean().round(3).to_dict()
        ev[name] = {"coverage": round(cov, 4), "median_half_width_pct": round(float(np.expm1(q).median() * 100), 1)}
        print(f"{name:32} calib ≤{cut.date()} → test after: coverage {cov:.1%} (target {1 - a.alpha:.0%}), "
              f"median ±{ev[name]['median_half_width_pct']}%, by borough {by}")

    table = fit_mondrian(p.score, p.group, p.age, a.alpha, a.rho, fallback=fb)
    doc = {"alpha": a.alpha, "level": 1 - a.alpha, "method": "mondrian split conformal, recency-weighted",
           "score": "|log y - log yhat|", "groups": "borough | predicted-price tier", "group_sep": "|",
           "tiers": [[lo, None if hi == np.inf else hi, n] for lo, hi, n in TIERS], "rho_per_month": a.rho,
           "calibration_rows": int(len(p)), "calibration_period": [str(p.sale_date.min().date()), str(p.sale_date.max().date())],
           "oot_medape_pct": round(float(ape.median() * 100), 2),
           "temporal_check": {"calibrate_until": str(cut.date()), "test_rows": int(len(test)), **ev},
           "quantiles": {k: round(float(v), 5) for k, v in table.items()}, "fitted": date.today().isoformat()}
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}: " + ", ".join(f"{k} ±{np.expm1(v):.0%}" for k, v in doc["quantiles"].items()))


if __name__ == "__main__":
    main()
