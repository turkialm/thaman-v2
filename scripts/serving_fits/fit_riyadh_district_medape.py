"""
fit_riyadh_district_medape.py
=============================
Per-district typical error for Riyadh (models/riyadh_meta.json district_medape: the "typical error" the
result card shows, and the uncalibrated range if no conformal table exists).

v17 (2026-12-18): MedAPE of the served price (point-in-time raw score x size adjustment) on MOJ open deeds
from 2026 Q1 on (quarters v17 never trained on), districts with >= MIN_DEEDS deeds; other districts fall
back to the single-deed MedAPE of their type. L-44 (2026-12-21): each quarter's deeds are size-adjusted with the
fit of the other quarters, so the figure is not in-sample. (The old table came from a 2026-06 model's holdout and was never refit.)

  python scripts/serving_fits/fit_riyadh_district_medape.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
import fit_riyadh_size_adjustment as A  # noqa: E402

META = ROOT / "models/riyadh_meta.json"
MIN_DEEDS = 20


def main():
    p = A.load()
    p["ape"] = np.abs(A.crossfit_pred(p) / p.psqm - 1) * 100     # L-44: size adjustment fitted on the other quarters
    g = p.groupby("district_ar").ape.agg(["median", "size"])
    tbl = {d: round(float(r["median"]), 2) for d, r in g[g["size"] >= MIN_DEEDS].iterrows()}
    meta = json.loads(META.read_text(encoding="utf-8"))
    meta["district_medape"] = tbl
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{len(tbl)} districts with >= {MIN_DEEDS} deeds (of {len(g)}); median {np.median(list(tbl.values())):.1f}%")


if __name__ == "__main__":
    main()
