"""
build_riyadh_timeadj_plots.py
=============================
Serving table for the Riyadh plots model (hybrid: plots priced by v18 + time-adjusted district price, apartments /
villas / buildings by v18). Rows of the leakage-checked time-adjusted table (research_notes/retrain_2026-12, scripts
01-04, checked by 07): residential plots, district key x quarter; every value of quarter q uses quarters before q.

Serving reads the row of the quarter after the served lag map's latest cell quarter (lags 2026 Q2 -> 2026 Q3), the
same pairing the model was scored on point in time (lag map before the deed's quarter, features of that quarter).
Later quarters exist in the table but extrapolate the index past the last deeds (2026 Q4 median log ratio +0.35):
never serve them while the lags stay at 2026 Q2 (L-42: fresh index + stale lags is worse).

  TIMEADJ_CSV=research_notes/retrain_2026-12/work_v18/timeadj_features.csv \
      python scripts/serving_fits/build_riyadh_timeadj_plots.py
"""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("TIMEADJ_CSV", ROOT / "research_notes/retrain_2026-12/work_v18/timeadj_features.csv"))
OUT = ROOT / "data/processed/riyadh_timeadj_plots.json"
COLS = ["ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
FIRST_Q = 20251


def main():
    t = pd.read_csv(SRC, encoding="utf-8-sig").drop_duplicates(["district_key", "ptype", "quarter_id"])
    t = t[(t.ptype == "plot") & (t.quarter_id >= FIRST_Q)]
    rows = {}
    for q, g in t.groupby("quarter_id"):
        rows[str(int(q))] = {k: [None if pd.isna(x) else round(float(x), 6) for x in v]
                             for k, v in zip(g.district_key, g[COLS].to_numpy())}
    OUT.write_text(json.dumps({"columns": COLS, "source": str(SRC.relative_to(ROOT)) if SRC.is_relative_to(ROOT) else SRC.name,
                               "quarters": rows}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{OUT.name}: {len(rows)} quarters x {len(next(iter(rows.values())))} districts, {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
