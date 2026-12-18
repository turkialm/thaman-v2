"""
refresh_riyadh_serving_lags.py
==============================
Rebuilds the Riyadh *serving* lag lookups in models/riyadh_meta.json from open data only (v17):

  district_type_lag_map    "district|type" -> {lag1, lag2, std1, quarter}   (district_type_lag1q/2q_psqm,
                                                                           district_lag1q_std_psqm)
  city_type_lag_fallback   type -> {lag1, std1, quarter}   (districts with no cell of that type)
  district_lag1q_std_global  std fill (the trainer's fill: median of its district_lag1q_std_psqm column)
  serving_lags_asof_quarter  latest quarter in the map

Source: data/processed/riyadh_district_type_quarter_medians.csv = the trainer's own district x type x
quarter rows (REGA sales indicators 2018 -> 2025 Q3, MOJ deed cells 2025 Q4 -> 2026 Q2), one row per
training row. Same rule as the trainer: per district x type the latest quarter's median is lag1, the one
before lag2, std1 = std of that quarter's rows (NaN -> the trainer's fill). The map is rebuilt from scratch:
no cell is carried over from an older map (the v16 map held Suhail cells; Suhail's terms forbid using its data).

Every district x type with any row since 2018 gets a cell; how old it is shows as the stale-district warning
(api/main.py _riyadh_lag_staleness). Villas and buildings have no MOJ type, so their cells end with REGA
(2025 Q3 / earlier); the fallback uses each type's own latest quarter.

  python scripts/serving_fits/refresh_riyadh_serving_lags.py --cells-from models/candidates/<run>/df.pkl
  python scripts/serving_fits/refresh_riyadh_serving_lags.py [--asof 20262] [--dry-run]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/processed/riyadh_district_type_quarter_medians.csv"
META = ROOT / "models/riyadh_meta.json"
TYPES = [("is_apartment", "apt"), ("is_villa", "villa"), ("is_residential_plot", "plot"), ("is_building", "bldg")]
FLAGS = [c for c, _ in TYPES]


def write_cells(df_pkl: Path) -> float:
    """Training rows (DUMP_DF=1 df.pkl) -> SRC; returns the trainer's std fill."""
    d = pd.read_pickle(df_pkl)
    out = d[["district_ar", "quarter_id", *FLAGS, "deed_counts", "sale_price_sar_sqm"]].rename(
        columns={"sale_price_sar_sqm": "y_true_psqm"})
    out = out.sort_values(["quarter_id", "district_ar", *FLAGS, "y_true_psqm"], kind="stable")
    out.to_csv(SRC, index=False, encoding="utf-8-sig")
    print(f"{len(out):,} training rows -> {SRC.relative_to(ROOT)} ({int(out.quarter_id.min())} -> {int(out.quarter_id.max())})")
    return float(d["district_lag1q_std_psqm"].median())


def build(asof: int | None = None, min_quarter: int = 20181, std_fill: float | None = None):
    h = pd.read_csv(SRC, encoding="utf-8-sig")
    h["t"] = np.select([h[c] == 1 for c in FLAGS], [t for _, t in TYPES], "other")
    h = h[(h.t != "other") & (h.quarter_id >= min_quarter)]
    if asof is not None:
        h = h[h.quarter_id <= asof]
    q = (h.groupby(["district_ar", "t", "quarter_id"]).y_true_psqm.agg(["median", "std"]).reset_index()
         .sort_values("quarter_id"))
    if std_fill is None:
        std_fill = float(json.loads(META.read_text(encoding="utf-8")).get("district_lag1q_std_global", 2000.0))
    lag_map = {}
    for (d, t), g in q.groupby(["district_ar", "t"]):
        s1 = g["std"].iloc[-1]
        lag_map[f"{d}|{t}"] = {"lag1": round(float(g["median"].iloc[-1]), 1),
                               "lag2": round(float(g["median"].iloc[-2] if len(g) >= 2 else g["median"].iloc[-1]), 1),
                               "std1": round(float(s1) if pd.notna(s1) else std_fill, 1),
                               "quarter": int(g.quarter_id.iloc[-1])}
    fallback = {}
    for t, g in q.groupby("t"):
        latest = g[g.quarter_id == g.quarter_id.max()]
        fallback[t] = {"lag1": round(float(latest["median"].median()), 1), "std1": round(std_fill, 1),
                       "quarter": int(g.quarter_id.max())}
    return lag_map, fallback, int(q.quarter_id.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells-from", type=Path, default=None, help="training dump (DUMP_DF=1) to rebuild the cell table from")
    ap.add_argument("--asof", type=int, default=None, help="use quarters <= this quarter_id (e.g. 20262)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    meta = json.loads(META.read_text(encoding="utf-8"))
    std_fill = write_cells(a.cells_from) if a.cells_from else None
    if std_fill is not None:
        meta["district_lag1q_std_global"] = round(std_fill, 2)
    lag_map, fallback, last = build(a.asof, std_fill=std_fill or meta.get("district_lag1q_std_global"))
    by_t = pd.Series([k.rsplit("|", 1)[1] for k in lag_map]).value_counts().to_dict()
    print(f"{len(lag_map)} district x type cells {by_t}, latest quarter {last}; "
          f"fallback {json.dumps(fallback, ensure_ascii=False)}")
    if a.dry_run:
        return
    new = {"district_type_lag_map": lag_map, "city_type_lag_fallback": fallback, "serving_lags_asof_quarter": last}
    if all(meta.get(k) == v for k, v in new.items()) and std_fill is None:
        print("lags unchanged: riyadh_meta.json left as is")
        return
    shutil.copy(META, META.with_suffix(".json.bak"))
    meta.update(new)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")   # ASCII escapes, as the trainer writes it
    print(f"updated {META.name} (backup {META.with_suffix('.json.bak').name})")


if __name__ == "__main__":
    sys.exit(main())
