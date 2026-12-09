"""
build_riyadh_new_features.py
============================
Candidate NEW Riyadh features, one row per district (district centroids), for testing
in a retrain. Nothing here is used by the live model.

  dist_<project>_m      distance from district centroid to Vision-2030 / landmark sites
  qol_<cat>_1500m       OSM places of each new category within 1.5 km of the centroid
  dist_qol_<cat>_m      distance to the nearest one
  rent_<type>_psqm      REGA/Ejar median annual rent per m² (apartment / villa / floor), last 4 quarters
  rent_contracts        number of rent contracts (liquidity of the rental market)
  sale_psqm_recent      median residential sale price per m² (deeds 2025-2026)
  price_to_rent         sale_psqm_recent / rent_apartment_psqm  (years of rent to buy)

Run after build_riyadh_deals.py + build_riyadh_market_tables.py:
  python scripts/data_riyadh/build_riyadh_new_features.py
Output: data/processed/riyadh_district_new_features.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
PROC = BASE / "data" / "processed"
NEW = BASE / "data" / "new_data_2026-12-09" / "riyadh"

# Site coordinates looked up in OpenStreetMap on 2026-12-09 (see megaprojects_osm_raw.json).
# New Murabba is not mapped in OSM (under construction) → left out on purpose.
SITES = {
    "kafd": (24.7675, 46.6430),               # مركز الملك عبدالله المالي
    "king_salman_park": (24.7227, 46.7197),   # main park area (former old airport)
    "diriyah_turaif": (24.7341, 46.5742),     # At-Turaif / Diriyah historic district
    "expo2030": (24.8849, 46.7083),           # الرياض إكسبو 2030 site
    "kkia_airport": (24.9563, 46.7087),       # King Khalid International Airport
    "boulevard_city": (24.7684, 46.6048),     # Boulevard Riyadh City
}
QOL_RADIUS_M = 1500


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def main():
    c = pd.read_csv(PROC / "district_centroids.csv", encoding="utf-8-sig")[["district_ar", "district_lat", "district_lon"]]
    c = c.dropna().drop_duplicates("district_ar").reset_index(drop=True)
    lat, lon = c.district_lat.values[:, None], c.district_lon.values[:, None]

    for k, (y, x) in SITES.items():
        c[f"dist_{k}_m"] = haversine(c.district_lat, c.district_lon, y, x).round(0)
    sb = NEW / "sports_boulevard_points.json"
    if sb.exists():
        pts = np.array(json.load(open(sb)))
        c["dist_sports_boulevard_m"] = haversine(lat, lon, pts[None, :, 0], pts[None, :, 1]).min(axis=1).round(0)

    q = pd.read_csv(NEW / "osm_qol" / "riyadh_qol_combined.csv", encoding="utf-8-sig")
    for cat, g in q.groupby("category"):
        d = haversine(lat, lon, g.lat.values[None, :], g.lon.values[None, :])
        c[f"qol_{cat}_1500m"] = (d <= QOL_RADIUS_M).sum(axis=1)
        c[f"dist_qol_{cat}_m"] = d.min(axis=1).round(0)

    r = pd.read_csv(PROC / "riyadh_rents_district.csv", encoding="utf-8-sig")
    r["qid"] = r.year * 10 + r.quarter
    r = r[r.qid >= sorted(r.qid.unique())[-4]]
    for t in ("apartment", "villa", "floor"):
        s = r[r.type_en == t].groupby("district_ar").avg_rent_psqm.median()
        c[f"rent_{t}_psqm"] = c.district_ar.map(s)
    c["rent_contracts"] = c.district_ar.map(r.groupby("district_ar").n_contracts.sum()).fillna(0)

    dq = pd.read_csv(PROC / "riyadh_district_quarter.csv", encoding="utf-8-sig")
    recent = dq[dq.year >= 2025]
    w = recent.assign(wx=recent.median_psqm * recent.n_deals).groupby("district_ar")
    c["sale_psqm_recent"] = c.district_ar.map((w.wx.sum() / w.n_deals.sum()).round(1))
    c["price_to_rent"] = (c.sale_psqm_recent / c.rent_apartment_psqm).round(2)

    c.to_csv(PROC / "riyadh_district_new_features.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(c)} districts × {c.shape[1] - 3} features → riyadh_district_new_features.csv")
    cov = c.drop(columns=["district_ar", "district_lat", "district_lon"]).notna().mean().round(2)
    print("coverage (share of districts with a value):")
    print(cov[cov < 1].to_string() if (cov < 1).any() else "  all 100%")
    print(c[["sale_psqm_recent", "rent_apartment_psqm", "price_to_rent"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
