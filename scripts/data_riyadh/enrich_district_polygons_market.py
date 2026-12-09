"""
enrich_district_polygons_market.py
==================================
Adds market properties from the 2026-12-09 data to the Riyadh district polygons
(display-only map overlays; the model does not read this file):

  rent_apartment_psqm   REGA/Ejar median annual rent per m², apartments (last 4 quarters)
  price_to_rent         recent sale SAR/m² ÷ annual apartment rent SAR/m²  (years)
  (price_change_1y removed: 2026 = Suhail, mostly plots; 2025 = MOJ all types → composition noise, ±50-130%)
  deeds_1y              residential deeds in the last 4 quarters
  growth_5y             median residential deed SAR/m² change 2020 → 2025, MOJ only (riyadh_market.json)

Run after build_riyadh_market_tables.py + build_riyadh_new_features.py + build_riyadh_market_json.py:
  python scripts/data_riyadh/enrich_district_polygons_market.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_riyadh_deals import norm  # noqa: E402

PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
POLY = PROC / "riyadh_district_polygons.geojson"
MIN_DEEDS = 10      # per 4-quarter window, else no price-change value


def main():
    nf = pd.read_csv(PROC / "riyadh_district_new_features.csv", encoding="utf-8-sig")
    nf["k"] = nf.district_ar.map(norm)
    nf = nf.set_index("k")

    dq = pd.read_csv(PROC / "riyadh_district_quarter.csv", encoding="utf-8-sig")
    dq["qid"] = dq.year * 4 + dq.quarter - 1
    last = dq.qid.max()
    def window(lo, hi):
        w = dq[(dq.qid > lo) & (dq.qid <= hi)].assign(wx=lambda d: d.median_psqm * d.n_deals)
        g = w.groupby("district_ar")
        return pd.DataFrame({"psqm": g.wx.sum() / g.n_deals.sum(), "n": g.n_deals.sum()})
    now, before = window(last - 4, last), window(last - 8, last - 4)
    ch = now.join(before, rsuffix="_prev")
    ch = ch[(ch.n >= MIN_DEEDS) & (ch.n_prev >= MIN_DEEDS)]
    ch["price_change_1y"] = (ch.psqm / ch.psqm_prev - 1).round(4)
    ch.index = ch.index.map(norm)
    deeds = now.n.copy(); deeds.index = deeds.index.map(norm)

    trends = json.load(open(PROC / "riyadh_market.json", encoding="utf-8"))["district_trends"]

    g = json.load(open(POLY, encoding="utf-8"))
    hits = {"rent": 0, "ptr": 0, "chg": 0}   # chg = growth_5y
    for f in g["features"]:
        p = f["properties"]; k = norm(p.get("name_ar", ""))
        for col in ("rent_apartment_psqm", "price_to_rent", "price_change_1y", "deeds_1y", "growth_5y"):
            p.pop(col, None)
        if k in nf.index:
            r = nf.loc[k]
            if pd.notna(r.rent_apartment_psqm):
                p["rent_apartment_psqm"] = round(float(r.rent_apartment_psqm), 1); hits["rent"] += 1
            if pd.notna(r.price_to_rent):
                p["price_to_rent"] = round(float(r.price_to_rent), 1); hits["ptr"] += 1
        if trends.get(k, {}).get("growth_5y") is not None:
            p["growth_5y"] = trends[k]["growth_5y"]; hits["chg"] += 1
        if k in deeds.index:
            p["deeds_1y"] = int(deeds.loc[k])
    json.dump(g, open(POLY, "w", encoding="utf-8"), ensure_ascii=False)
    n = len(g["features"])
    print(f"{n} polygons | rent {hits['rent']} | price-to-rent {hits['ptr']} | 5y growth {hits['chg']} "
          f"(window ends {int(last // 4)}Q{int(last % 4) + 1})")


if __name__ == "__main__":
    main()
