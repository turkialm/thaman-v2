"""
03_time_index.py: district price cells and a quarterly price index per type and area of Riyadh.

Inputs : typed deals from 02 (MOJ open deeds 2020-2026Q2) and REGA district x type cells (2024Q1-2025Q3).
v17 (no Suhail, 2026-12-18): REGA is the reference level; the MOJ offset is measured against REGA only.
Outputs: --cells  one row per (source, type, district, quarter): n, median log psqm, and the same moved onto a
                  common level (log_psqm_adj) using source offsets measured where sources overlap
         --index  one row per (type, region, quarter): growth from the previous quarter and the chained log index

Index method (matched districts, so a change in the mix of districts does not look like a price change):
  growth(q-1 -> q) for a region = weighted median, over districts with >= MIN_N deals in both quarters in the
  same source, of log(median_q / median_q-1); weight = min(n_q, n_q-1).
  Each region's growth is shrunk to the city growth for that type: (W*g_region + K*g_city) / (W + K).
  Sources never mix inside one district pair, so the MOJ <-> REGA hand-over adds no jump.
Regions: 5 km rings around the old centre, split N/E/S/W (see common.region_of).

  python 03_time_index.py --deals work/deals_typed.csv.gz --rega ../data/rega_sales_district_type \
      --cells work/cells.csv.gz --index work/time_index.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import ALIAS_KEYS, load_rega_sales, norm, region_of

MIN_N = 3          # deals per district-quarter cell
MIN_CONF = 0.8     # labeller confidence needed to use a predicted type
K_SHRINK = 30.0    # pseudo-weight of the city growth when shrinking a region's growth


def wmedian(x, w):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1] / 2)])


def deal_cells(d: pd.DataFrame) -> pd.DataFrame:
    d = d[(d.type_conf >= MIN_CONF) & d.type_final.isin(["plot", "apartment", "built"])]
    d = d[~((d.cls == "commercial") & (d.type_final != "apartment"))]
    d = d[d.area.between(30, 20_000) & (d.price >= 50_000) & d.psqm.between(300, 30_000)]
    d = d.assign(lp=np.log(d.psqm), district_key=d.district_ar.map(norm).replace(ALIAS_KEYS))
    g = d.groupby(["source", "type_final", "district_key", "quarter_id"])
    c = g.agg(n=("lp", "size"), log_psqm=("lp", "median"), district_ar=("district_ar", "first"),
              lat=("lat", "first"), lon=("lon", "first")).reset_index().rename(columns={"type_final": "type"})
    return c


def rega_cells(folder: Path, loc: pd.DataFrame) -> pd.DataFrame:
    r = load_rega_sales(folder)
    r = r[(r.district_ar != "") & r.label.isin(["plot", "apartment", "built"]) & (r.use == "سكني")]
    r = r[(r.area > 0) & (r.value > 0)]
    r["district_key"] = r.district_ar.map(norm).replace(ALIAS_KEYS)
    c = (r.groupby(["label", "district_key", "quarter_id"])
         .agg(n=("n_deeds", "sum"), value=("value", "sum"), area=("area", "sum"), district_ar=("district_ar", "first"))
         .reset_index().rename(columns={"label": "type"}))
    c["log_psqm"] = np.log(c.value / c.area)           # REGA gives totals: area-weighted mean, not a median
    c["source"] = "rega"
    c = c.merge(loc, on="district_key", how="left")
    return c.drop(columns=["value", "area"])


def source_offsets(c: pd.DataFrame, until: int) -> dict:
    """log level of each source vs REGA, per type, from districts seen by both in the same quarter.
    Only quarters before `until` (the test cutoff) are used, so test-period prices never set the offsets."""
    assert set(c.source) <= {"moj", "rega"}, set(c.source)
    off = {}
    piv = c[(c.n >= MIN_N) & (c.quarter_id < until)].pivot_table(index=["type", "district_key", "quarter_id"], columns="source", values="log_psqm")
    for t in ("plot", "apartment", "built"):
        p = piv.xs(t, level="type") if t in piv.index.get_level_values(0) else pd.DataFrame()
        o_mr = (p["moj"] - p["rega"]).dropna() if {"moj", "rega"} <= set(p) else pd.Series(dtype=float)
        mr = o_mr.median() if len(o_mr) >= 10 else 0.0
        off[(t, "rega")], off[(t, "moj")] = 0.0, mr
        print(f"  offset {t:9s}: moj-rega {mr:+.3f} (n={len(o_mr)} district-quarters before {until})")
    return off


def chain_index(c: pd.DataFrame) -> pd.DataFrame:
    c = c[c.n >= MIN_N].copy()
    rows = []
    qs = sorted(c.quarter_id.unique())
    for t in ("plot", "apartment", "built"):
        ct = c[c.type == t]
        for q0, q1 in zip(qs[:-1], qs[1:]):
            a = ct[ct.quarter_id == q0].set_index(["source", "district_key"])
            b = ct[ct.quarter_id == q1].set_index(["source", "district_key"])
            j = a[["log_psqm", "n", "region"]].join(b[["log_psqm", "n"]], lsuffix="0", rsuffix="1", how="inner")
            if j.empty:
                g_city, w_city = np.nan, 0.0
            else:
                j["g"], j["w"] = j.log_psqm1 - j.log_psqm0, np.minimum(j.n0, j.n1)
                g_city, w_city = wmedian(j.g, j.w), float(j.w.sum())
            rows.append(dict(type=t, region="city", quarter_id=q1, growth=g_city, weight=w_city, pairs=len(j)))
            for reg in sorted(c.region.dropna().unique()):
                jr = j[j.region == reg] if not j.empty else j
                if jr.empty or np.isnan(g_city):
                    g = g_city
                    w = 0.0
                else:
                    w = float(jr.w.sum())
                    g = (w * wmedian(jr.g, jr.w) + K_SHRINK * g_city) / (w + K_SHRINK)
                rows.append(dict(type=t, region=reg, quarter_id=q1, growth=g, weight=w, pairs=len(jr)))
    ix = pd.DataFrame(rows)
    ix["growth"] = ix.growth.fillna(0.0)               # no overlapping data at all -> assume flat
    ix = ix.sort_values(["type", "region", "quarter_id"])
    ix["log_index"] = ix.groupby(["type", "region"]).growth.cumsum()
    return ix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=Path, required=True)
    ap.add_argument("--rega", type=Path, required=True)
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--offset-until", type=int, default=20261, help="same as the trainer's CUTOFF")
    a = ap.parse_args()

    d = pd.read_csv(a.deals, low_memory=False)
    c = deal_cells(d)
    loc = c.groupby("district_key")[["lat", "lon"]].first().reset_index()
    c = pd.concat([c, rega_cells(a.rega, loc)], ignore_index=True)
    c["region"] = region_of(c.lat, c.lon)
    print("cells per source:", c.groupby("source").size().to_dict())
    off = source_offsets(c, a.offset_until)
    c["log_psqm_adj"] = c.log_psqm - [off[(t, s)] for t, s in zip(c.type, c.source)]
    ix = chain_index(c)

    a.cells.parent.mkdir(parents=True, exist_ok=True)
    c.to_csv(a.cells, index=False, encoding="utf-8-sig")
    ix.to_csv(a.index, index=False, encoding="utf-8-sig")
    city = ix[ix.region == "city"].pivot(index="quarter_id", columns="type", values="log_index")
    print("\nCity index (exp(log), first quarter = 1.00):")
    print(np.exp(city).round(3).to_string())
    yoy = np.exp(city.diff(4)).sub(1).round(3)
    print("\nYear-on-year change, last 6 quarters (compare GASTAT Q3 2026: villas -7.7%, plots +4.9%, apts +1.7%):")
    print(yoy.tail(6).to_string())


if __name__ == "__main__":
    main()
