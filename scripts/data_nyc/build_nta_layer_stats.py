"""
build_nta_layer_stats.py
========================
Precompute per-NTA median stats for the NYC choropleth overlays (/layers/nta).

The source feature CSVs (features*.csv) are training-only and never ship to the
HF Space, so the API reads this small JSON instead. Re-run after any feature
CSV refresh and commit the output.

Output: data/processed/nta_layer_stats.json
Run:    python scripts/data_nyc/build_nta_layer_stats.py
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)

from api.main import _compute_nta_stats  # noqa: E402

OUT = os.path.join(BASE, "data", "processed", "nta_layer_stats.json")

if __name__ == "__main__":
    stats = _compute_nta_stats()
    if not stats:
        sys.exit("No feature CSVs found — nothing written.")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(stats, f, separators=(",", ":"), sort_keys=True)
    keys = sorted({k for v in stats.values() for k in v})
    print(f"Wrote {OUT}: {len(stats)} NTAs, {len(keys)} stats")
    print("  " + ", ".join(keys))
