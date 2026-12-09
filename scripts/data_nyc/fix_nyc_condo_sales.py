"""
fix_nyc_condo_sales.py
======================
Repairs condo unit sales in data/raw/sales_geocoded.csv.

The Feb 2025+ sales were appended by joining PLUTO on borough/block/lot, but condo UNITS have their own
lots (1001+) that PLUTO doesn't list (it lists the condo's billing lot, 7501+). So ~38k condo sales of
2025-26 kept their sale record but lost bldgclass, bin, nta and (56%) coordinates; anything filtering on
bldgclass saw condo sales "vanish" after 2024 (9,882 -> 69).

For rows with bldgclass empty:
  1. bldgclass   <- building_class_at_time_of_sale (the sale record's own class)
  2. location    <- same building's earlier rows (borough + street address before the unit), which carry
                    bin / lat / lon / nta from the 2022-24 geocoding
  3. else        <- the block's condo billing lot (PLUTO 26v3, lot >= 7501; nearest by house number if several)
  4. nta         <- point-in-polygon for every located row still missing it (not only condos)
Writes the file in place (backup .bak) and prints before/after counts.

  python scripts/data_nyc/fix_nyc_condo_sales.py
"""
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SALES = ROOT / "data/raw/sales_geocoded.csv"
PLUTO = ROOT / "data/new_data_2026-12-09/nyc/pluto_26v3.csv"


def stem(addr):
    s = str(addr).split(",")[0].upper()
    s = re.sub(r"\b(STREET|ST)\b", "ST", s)
    s = re.sub(r"\b(AVENUE|AVE)\b", "AVE", s)
    s = re.sub(r"(\d+)(ST|ND|RD|TH)\b", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def main():
    d = pd.read_csv(SALES, low_memory=False)
    y = pd.to_datetime(d.sale_date).dt.year
    bad = d.bldgclass.isna() & d.building_class_at_time_of_sale.notna()
    before = {"rows_fixed": int(bad.sum()), "with_latlon": int((bad & d.latitude.notna()).sum())}
    print("before: PLUTO-class R by year", d[d.bldgclass.fillna("").str[:1] == "R"].groupby(y).size().to_dict())
    d.loc[bad, "bldgclass"] = d.loc[bad, "building_class_at_time_of_sale"].str.strip()

    d["_stem"] = d.borough.astype(str) + "|" + d.address.map(stem)
    good = d[~bad & d.latitude.notna() & d.bin.notna()]
    ref = good.groupby("_stem").agg(lat=("latitude", "median"), lon=("longitude", "median"),
                                    bin=("bin", lambda s: s.mode().iloc[0]), nta=("nta", lambda s: s.mode().iloc[0] if s.notna().any() else np.nan))
    hit = bad & d._stem.isin(ref.index)
    r = ref.reindex(d.loc[hit, "_stem"])
    for c_src, c_dst in (("lat", "latitude"), ("lon", "longitude"), ("bin", "bin"), ("nta", "nta")):
        d.loc[hit, c_dst] = r[c_src].values

    p = pd.read_csv(PLUTO, low_memory=False, usecols=["borough", "block", "lot", "address", "latitude", "longitude", "condono"])
    bmap = {"MN": 1, "BX": 2, "BK": 3, "QN": 4, "SI": 5}
    p["boro"] = p.borough.map(bmap).fillna(pd.to_numeric(p.borough, errors="coerce"))
    bill = p[(p.lot >= 7501) & p.latitude.notna()].copy()
    bill["hn"] = pd.to_numeric(bill.address.str.extract(r"^(\d+)")[0], errors="coerce")
    groups = {k: g for k, g in bill.groupby(["boro", "block"])}
    rest = bad & ~hit
    n_bill = 0
    for i in d.index[rest]:
        g = groups.get((d.at[i, "borough"], d.at[i, "block"]))
        if g is None:
            continue
        if len(g) > 1:
            hn = pd.to_numeric(re.match(r"\s*(\d+)", str(d.at[i, "address"])).group(1) if re.match(r"\s*(\d+)", str(d.at[i, "address"])) else np.nan)
            g = g.iloc[[int(np.nanargmin(np.abs(g.hn.values - hn)))]] if hn == hn and g.hn.notna().any() else g.iloc[[0]]
        d.at[i, "latitude"], d.at[i, "longitude"] = float(g.latitude.iloc[0]), float(g.longitude.iloc[0])
        n_bill += 1

    # any located row without an NTA (the 2025-26 append left 73% of ALL its rows without one)
    need = d.nta.isna() & d.latitude.notna()
    print(f"NTA by point-in-polygon for {int(need.sum()):,} located rows")
    if need.any():
        from api.spatial import SpatialLookup
        sp = SpatialLookup()
        d.loc[need, "nta"] = [sp._nta_for_point(a, b) for a, b in zip(d.loc[need, "latitude"], d.loc[need, "longitude"])]
    d = d.drop(columns="_stem")
    after = {"matched_building": int(hit.sum()), "billing_lot": n_bill,
             "with_latlon": int((bad & d.latitude.notna()).sum()), "with_bin": int((bad & d.bin.notna()).sum()),
             "with_nta": int((bad & d.nta.notna()).sum())}
    print("fixed rows:", before, "->", after)
    print("after: class R by year", d[d.bldgclass.fillna("").str[:1] == "R"].groupby(y).size().to_dict())
    shutil.copy(SALES, SALES.with_suffix(".csv.bak"))
    d.to_csv(SALES, index=False)
    print(f"wrote {SALES.relative_to(ROOT)} (backup .bak)")


if __name__ == "__main__":
    main()
