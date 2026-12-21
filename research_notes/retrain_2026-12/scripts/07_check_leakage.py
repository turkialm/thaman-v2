"""
07_check_leakage.py: proves the time-adjusted features for quarter q use nothing from q or later.

For each test quarter it throws away every cell from that quarter onwards, rebuilds the price index and
the features from what is left, and compares them with the full table. Any difference = leakage.
(Source level offsets are fixed constants fitted on quarters before the test cutoff; see 03 --offset-until.)

  python 07_check_leakage.py --cells work/cells.csv.gz --index work/time_index.csv \
      --features work/timeadj_features.csv --quarters 20234 20252 20261 20262
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", "").lstrip("0123456789_"), HERE / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ti, tf = load("03_time_index.py"), load("04_time_adjusted_features.py")
ap = argparse.ArgumentParser()
ap.add_argument("--cells", type=Path, required=True)
ap.add_argument("--index", type=Path, required=True)
ap.add_argument("--features", type=Path, required=True)
ap.add_argument("--quarters", type=int, nargs="+", default=[20234, 20252, 20261, 20262])
a = ap.parse_args()

cells = pd.read_csv(a.cells, low_memory=False)
full = pd.read_csv(a.features)
cols = ["ta_last_lpsqm", "ta_last_q", "ta_stale", "ta_log_ratio", "ta_timeadj_psqm", "ta_mom", "ta_yoy"]
bad = 0
for q in a.quarters:
    past = cells[cells.quarter_id < q]
    ix = ti.chain_index(past)
    f = tf.build(past, ix, q, q)
    m = full[full.quarter_id == q].merge(f, on=["district_key", "ptype", "quarter_id"], suffixes=("", "_past"))
    diff = max(float(np.nanmax(np.abs(m[c] - m[c + "_past"]))) if len(m) else 0.0 for c in cols)
    ok = diff < 1e-9 and len(m) == (full.quarter_id == q).sum()
    bad += not ok
    print(f"  quarter {q}: {len(m):5d} rows compared, max difference {diff:.2e}  {'OK' if ok else 'LEAK'}")
print("RESULT:", "no leakage" if bad == 0 else f"LEAKAGE in {bad} quarter(s)")
sys.exit(1 if bad else 0)
