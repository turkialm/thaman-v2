"""
fit_conformal_riyadh.py
=======================
Fits the Riyadh prediction interval (models/conformal.py) on the live model's out-of-time
holdout predictions and writes data/processed/conformal_riyadh.json.

  python scripts/fit_conformal_riyadh.py [--alpha 0.2] [--rho 0.7]

Groups: property type × liquidity (district deed count ≥ calibration median = "thick").
Honest check before fitting: calibrate on 2025 only, test on 2026 (a later, unseen period),
report coverage and width per method. The production table is then fitted on the whole
holdout (2025 Q1 → latest), because the newest quarters are the best calibration data.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.conformal import fit_mondrian  # noqa: E402

SRC = ROOT / "data/processed/holdout_preds_riyadh.csv"
OUT = ROOT / "data/processed/conformal_riyadh.json"
TYPES = [("is_apartment", "apartment"), ("is_villa", "villa"), ("is_residential_plot", "residential_plot"), ("is_building", "building")]


def prepare(path, thick_at=None):
    h = pd.read_csv(path, encoding="utf-8-sig")
    h["score"] = np.abs(np.log(h.y_true_psqm) - np.log(h.y_pred_psqm))
    h["type"] = np.select([h[c] == 1 for c, _ in TYPES], [t for _, t in TYPES], "other")
    thick_at = float(h.deed_counts.median()) if thick_at is None else thick_at
    h["group"] = h["type"] + "|" + np.where(h.deed_counts >= thick_at, "thick", "thin")
    h["age"] = (h.quarter_id // 10) * 4 + h.quarter_id % 10          # quarter index
    return h, thick_at


def lookup(table, g):
    for k in (g, g.split("|")[0], "__all__"):
        if k in table and np.isfinite(table[k]):
            return table[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--rho", type=float, default=0.7)
    a = ap.parse_args()
    h, thick_at = prepare(SRC)
    first_year = int(h.quarter_id.min() // 10)
    cal, test = h[h.quarter_id // 10 == first_year], h[h.quarter_id // 10 > first_year]
    fb = lambda g: g.split("|")[0]

    evaluation = {}
    for name, rho, grp in [("global", None, None), ("mondrian_type_liquidity", None, "group"),
                           ("mondrian_type_liquidity_recency", a.rho, "group")]:
        groups = cal[grp] if grp else np.full(len(cal), "__all__")
        t = fit_mondrian(cal.score, groups, cal.age, a.alpha, rho, fallback=fb if grp else None)
        q = test[grp].map(lambda g: lookup(t, g)) if grp else pd.Series(t["__all__"], index=test.index)
        evaluation[name] = {"coverage": round(float((test.score <= q).mean()), 4),
                            "median_half_width_pct": round(float(np.expm1(q).median() * 100), 1)}
        print(f"{name:34} calib {first_year} → test later: coverage {evaluation[name]['coverage']:.1%} "
              f"(target {1 - a.alpha:.0%}), median ±{evaluation[name]['median_half_width_pct']}%")

    table = fit_mondrian(h.score, h.group, h.age, a.alpha, a.rho, fallback=fb)
    doc = {"alpha": a.alpha, "level": 1 - a.alpha, "method": "mondrian split conformal, recency-weighted",
           "score": "|log y - log yhat|", "groups": "property type | liquidity", "group_sep": "|",
           "thick_if_deeds_ge": thick_at, "rho_per_quarter": a.rho,
           "calibration_rows": int(len(h)), "calibration_quarters": [int(h.quarter_id.min()), int(h.quarter_id.max())],
           "temporal_check": {"calibrate": first_year, "test": f"> {first_year}", "test_rows": int(len(test)), **evaluation},
           "quantiles": {k: round(float(v), 5) for k, v in table.items()}, "fitted": date.today().isoformat()}
    OUT.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}: " + ", ".join(f"{k} ±{np.expm1(v):.0%}" for k, v in doc["quantiles"].items()))


if __name__ == "__main__":
    main()
