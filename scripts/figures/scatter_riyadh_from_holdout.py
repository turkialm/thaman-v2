"""
scatter_riyadh_from_holdout.py
==============================
Builds data/processed/scatter_riyadh.json (Analytics "Predicted vs Actual — Riyadh")
straight from the live model's holdout dump, so the chart shows exactly the
predictions the reported metrics were computed on.

  python scripts/figures/scatter_riyadh_from_holdout.py [holdout_csv]

Default input: models/candidates/riyadh_v13a/holdout_preds_riyadh.csv
(written by training/archive/train_stack_riyadh_v13.py).
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

BASE = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data/processed/holdout_preds_riyadh.csv"   # live model's holdout dump
OUT = BASE / "data/processed/scatter_riyadh.json"
N_SAMPLE = 800

d = pd.read_csv(SRC, encoding="utf-8-sig")
d["type"] = np.select(
    [d.is_apartment == 1, d.is_villa == 1, d.is_residential_plot == 1, d.is_building == 1],
    ["Apartment", "Villa", "Plot", "Building"], "Other")
meta = json.load(open(BASE / "models/riyadh_meta.json"))
r2 = r2_score(np.log1p(d.y_true_psqm), np.log1p(d.y_pred_psqm))
s = d.sample(n=min(N_SAMPLE, len(d)), random_state=42)
out = {
    "meta": {"model": meta.get("model_version", "riyadh"), "r2": round(float(r2), 4),
             "medape": round(float(d.ape_pct.median()), 2), "n_total": int(len(d)),
             "n_sample": int(len(s)), "generated": date.today().isoformat()},
    "points": [{"actual": int(round(r.y_true_psqm)), "predicted": int(round(r.y_pred_psqm)),
                "type": r.type, "error_pct": round(float(r.ape_pct), 1)} for r in s.itertuples()],
}
json.dump(out, open(OUT, "w"))
print(out["meta"])
