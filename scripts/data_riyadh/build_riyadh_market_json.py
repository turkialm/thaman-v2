"""
build_riyadh_market_json.py
===========================
Builds data/processed/riyadh_market.json, served by /riyadh/district-trend and
/riyadh/market-index (api/riyadh_market.py). Display only; the model never reads it.

district_trends — yearly median residential SAR/m² per district, 2020 → latest.
    ONE source only (MOJ notary deeds, class = residential, clean rows) so that years
    are comparable: Suhail (2025+) has a different property mix and is left out.
    A year is kept only with >= MIN_DEALS deeds; the last year is flagged partial
    when it does not have all 4 quarters.
index — GASTAT Real Estate Price Index (REPI), Riyadh + KSA by type, quarterly.

Inputs (from build_riyadh_deals.py / build_riyadh_market_tables.py):
    data/processed/riyadh_deals_2020_2026.csv, data/processed/riyadh_rei.csv
Run:  python scripts/data_riyadh/build_riyadh_market_json.py
"""
import json
import math
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_riyadh_deals import norm  # noqa: E402  (api/riyadh_market.norm_district must match; see tests)

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
OUT = PROC / "riyadh_market.json"
MIN_DEALS = 10
GROWTH_FROM, GROWTH_TO = 2020, 2025          # 5-year change, both full years


def district_trends():
    d = pd.read_csv(PROC / "riyadh_deals_2020_2026.csv", encoding="utf-8-sig", low_memory=False,
                    usecols=["source", "year", "quarter", "class", "clean", "known_district", "district_ar", "psqm"])
    d = d[(d.source == "moj") & d.clean & d.known_district & (d["class"] == "residential")]
    last_year = int(d.year.max())
    partial = d[d.year == last_year].quarter.nunique() < 4
    g = d.groupby(["district_ar", "year"]).psqm.agg(["median", "size"]).reset_index()
    g = g[g["size"] >= MIN_DEALS]
    out = {}
    for name, x in g.groupby("district_ar"):
        x = x.sort_values("year")
        if len(x) < 3:                          # a trend needs at least 3 points
            continue
        med = dict(zip(x.year, x["median"]))
        growth = (med[GROWTH_TO] / med[GROWTH_FROM] - 1) if GROWTH_FROM in med and GROWTH_TO in med else None
        out[norm(name)] = {
            "name_ar": name,
            "years": [int(y) for y in x.year],
            "median_psqm": [round(float(v)) for v in x["median"]],
            "deals": [int(n) for n in x["size"]],
            "growth_5y": None if growth is None else round(growth, 4),
        }
    meta = {"source": "MOJ notary deeds (residential)", "min_deals_per_year": MIN_DEALS,
            "last_year": last_year, "last_year_partial": bool(partial),
            "growth_window": [GROWTH_FROM, GROWTH_TO]}
    return out, meta


def market_index():
    r = pd.read_csv(PROC / "riyadh_rei.csv")
    clean = lambda s: [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 2) for v in s]
    cols = [c for c in r.columns if c not in ("year", "quarter")]
    return {"source": "GASTAT Real Estate Price Index (base 2023 = 100)",
            "quarters": [f"{int(y)} Q{int(q)}" for y, q in zip(r.year, r.quarter)],
            "series": {c: clean(r[c]) for c in cols}}


def main():
    trends, tmeta = district_trends()
    idx = market_index()
    doc = {"generated": date.today().isoformat(), "trends_meta": tmeta, "district_trends": trends, "index": idx}
    OUT.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    g = [v["growth_5y"] for v in trends.values() if v["growth_5y"] is not None]
    print(f"{OUT.name}: {len(trends)} districts (growth_5y for {len(g)}, median {pd.Series(g).median():+.1%}), "
          f"index {idx['quarters'][0]} → {idx['quarters'][-1]}, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
