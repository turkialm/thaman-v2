"""
refresh_riyadh_serving_lags.py
==============================
Rebuilds the Riyadh *serving* lag lookups in models/riyadh_meta.json:

  district_type_lag_map   "district|type" -> {lag1, lag2, std1}   (features district_type_lag1q/2q_psqm)

Only lag1/lag2 are refreshed. std1 keeps its old value: the dump has one row per cell, so its std is
not the quantity the old map holds. city_type_lag_fallback (districts with no data, mostly outskirts)
is left alone: a median over data-rich districts would roughly double the plot fallback.

These are the model's most important inputs (last-quarter district×type price). train_stack_riyadh_v13.py
rebuilt the district-level map in the stack pickle but never this one, so v13 served the v12-era values.

Same rule as the trainer's district map: per district×type, the latest available quarter's median is
lag1 and the one before is lag2. Source = the trainer's own district×type×quarter rows (the holdout
dump, 2025 Q1 onward), so values match the training feature definition exactly.

  python scripts/serving_fits/refresh_riyadh_serving_lags.py [--asof 20263] [--dry-run]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_TRAIN_SRC = ROOT / "data/processed/riyadh_district_type_quarter_medians.csv"
_SERVE_SRC = ROOT / "data/processed/riyadh_district_type_quarter_medians_serving.csv"   # + Suhail relabels (L-29)
SRC = _SERVE_SRC if _SERVE_SRC.exists() else _TRAIN_SRC   # trainer rows 2025 Q1+, split from the v13 holdout dump
META = ROOT / "models/riyadh_meta.json"
TYPES = [("is_apartment", "apt"), ("is_villa", "villa"), ("is_residential_plot", "plot"), ("is_building", "bldg")]


def build(asof: int | None = None, min_quarter: int = 20251):
    h = pd.read_csv(SRC, encoding="utf-8-sig")
    h["t"] = np.select([h[c] == 1 for c, _ in TYPES], [t for _, t in TYPES], "other")
    h = h[(h.t != "other") & (h.quarter_id >= min_quarter)]
    if asof is not None:
        h = h[h.quarter_id <= asof]
    q = (h.groupby(["district_ar", "t", "quarter_id"]).y_true_psqm.agg(["median", "std"]).reset_index()
         .sort_values("quarter_id"))
    global_std = float(q["std"].median()) if q["std"].notna().any() else float(h.y_true_psqm.std())
    lag_map = {}
    for (d, t), g in q.groupby(["district_ar", "t"]):
        lag1 = float(g["median"].iloc[-1])
        lag2 = float(g["median"].iloc[-2]) if len(g) >= 2 else lag1
        std1 = g["std"].iloc[-1]
        lag_map[f"{d}|{t}"] = {"lag1": round(lag1, 1), "lag2": round(lag2, 1),
                               "std1": round(float(std1) if pd.notna(std1) else global_std, 1),
                               "quarter": int(g.quarter_id.iloc[-1])}
    last = int(q.quarter_id.max())
    latest = q[q.quarter_id == last]
    fallback = {t: {"lag1": round(float(g["median"].median()), 1), "std1": round(global_std, 1)}
                for t, g in latest.groupby("t")}
    return lag_map, fallback, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", type=int, default=None, help="use quarters <= this quarter_id (e.g. 20263)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    lag_map, fallback, last = build(a.asof)
    meta = json.loads(META.read_text(encoding="utf-8"))
    old = meta.get("district_type_lag_map", {})
    common = [k for k in lag_map if k in old]
    ratio = np.median([lag_map[k]["lag1"] / old[k]["lag1"] for k in common if old[k].get("lag1")])
    print(f"{len(lag_map)} district×type cells rebuilt from 2025+ rows (map has {len(old)}; the rest keep their "
          f"values), latest quarter {last}; median new/old lag1 = {ratio:.2f} over {len(common)} shared cells")
    if a.dry_run:
        return
    merged = dict(old)                                       # cells without 2025+ rows keep their old values
    for k, v in lag_map.items():
        merged[k] = {**old.get(k, {"std1": v["std1"]}), "lag1": v["lag1"], "lag2": v["lag2"], "quarter": v["quarter"]}
    if merged == old and meta.get("serving_lags_asof_quarter") == last:
        print("lags unchanged: riyadh_meta.json left as is")
        return
    shutil.copy(META, META.with_suffix(".json.bak"))
    meta["district_type_lag_map"] = merged
    meta["serving_lags_asof_quarter"] = last
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")   # ASCII escapes, as the trainer writes it
    print(f"updated {META.name} (backup {META.with_suffix('.json.bak').name})")


if __name__ == "__main__":
    sys.exit(main())
