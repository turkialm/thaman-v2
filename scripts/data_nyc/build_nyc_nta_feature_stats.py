"""
build_nyc_nta_feature_stats.py
==============================
Per-NTA feature medians served for every NYC prediction (crime, income, POI, environment, FAR, ...),
computed from the NYC training table (data/processed/features_v7.csv) and written to the small,
git-tracked data/processed/nyc_nta_feature_stats.json so local and the HF Space serve identical values
(the Space has no features_v7.csv).

  python scripts/data_nyc/build_nyc_nta_feature_stats.py
"""
import json
import math
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.spatial import compute_nta_feature_stats  # noqa: E402

SRC = ROOT / "data/processed/features_v7.csv"
OUT = ROOT / "data/processed/nyc_nta_feature_stats.json"


def clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 6)


df = pl.read_csv(SRC, infer_schema_length=20000)
nta, glob, boro = compute_nta_feature_stats(df)

# nta_price_trend_slope (v10): the trainer never saved its map. Same definition as
# train_nyc_stack.py: work set = first 85% by sale_date; per NTA, OLS slope of yearly mean
# log1p(price) on sale_year; NTAs with < 2 years → 0; unseen NTAs → median slope.
import numpy as np  # noqa: E402
work = df.sort("sale_date").head(int(len(df) * 0.85))
yr = (work.with_columns(pl.col("sale_price").log1p().alias("_lp"))
      .group_by(["ntacode", "sale_year"]).agg(pl.col("_lp").mean()).sort(["ntacode", "sale_year"]))
slopes = {}
for (code,), g in yr.partition_by("ntacode", as_dict=True).items():
    y, p = g["sale_year"].to_numpy().astype(float), g["_lp"].to_numpy().astype(float)
    slopes[str(code)] = round(float(np.dot(y - y.mean(), p - p.mean()) / (np.dot(y - y.mean(), y - y.mean()) + 1e-10)), 6) if len(y) >= 2 else 0.0
for code, v in slopes.items():
    nta.setdefault(code, {})["nta_price_trend_slope"] = v
glob["nta_price_trend_slope"] = float(np.median(list(slopes.values())))
doc = {"source": SRC.name, "nta_stats": {k: {c: clean(v) for c, v in d.items()} for k, d in nta.items() if k},
       "global_medians": {c: clean(v) for c, v in glob.items()},
       "borough_median_income": {str(int(k)): clean(v) for k, v in boro.items() if k is not None}}
OUT.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT.name}: {len(doc['nta_stats'])} NTAs, {len(doc['global_medians'])} columns, {OUT.stat().st_size // 1024} KB")
