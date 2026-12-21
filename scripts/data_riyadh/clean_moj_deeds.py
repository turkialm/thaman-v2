"""
clean_moj_deeds.py
==================
Individual Riyadh-city sale deeds from the Ministry of Justice open data (open.data.gov.sa, MOJ quarterly
sale files, Saudi open data licence), cleaned for THAMAN's Suhail-free Riyadh model (v17):

  training cells (2025 Q4 -> 2026 Q2, train_riyadh_stack.py EXP=mojext), serving lags, point-in-time
  scores for the size adjustment and the price ranges, the monitor's Riyadh cases.

Rules (unchanged from the 2026-12-16 evaluation): Riyadh city, residential, single-property deeds,
300-60k SAR/m2, area >= 20 m2, price >= 50k SAR; districts matched to THAMAN's polygons/centroids;
type by area (MOJ has no type after 2023: < 250 m2 apartment, else plot_or_villa); bulk batches collapsed
to one deal (L-23); IQR outliers per district x type (cells >= 5) dropped *within each batch*.
Batches = the windows the deeds were first cleaned in (2025 Q3 - 2026 Q1, then 2026 Q2), so the
output reproduces the training input exactly. MOJ stops carrying Riyadh city after 2026 Q2
(deeds moved to the Real Estate Registry), so there is no later batch.

    python scripts/data_riyadh/clean_moj_deeds.py  ->  data/processed/riyadh_moj_deeds.csv
                                                   + data/processed/riyadh_moj_deeds_iqr_outliers.csv

L-45 (2026-12-21): the IQR rule uses the batch's own deeds, so a test deed dropped by it is dropped by its own
price (a real request never is). The training input keeps the rule (riyadh_moj_deeds.csv, unchanged); the
dropped deeds go to a second file so point-in-time scores, the deed error and the price ranges cover every deed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from api.riyadh_market import norm_district  # noqa: E402  THAMAN's own matcher

OUT = REPO / "data/processed/riyadh_moj_deeds.csv"
OUT_IQR = REPO / "data/processed/riyadh_moj_deeds_iqr_outliers.csv"
BATCHES = [("2025-07-01", "2026-04-01"), ("2026-04-01", "2026-07-01")]
SRC = REPO / "data/new_data_2026-12-09/riyadh/moj_sales_official"
FILES = ["moj_sales_2025_Q3.csv", "moj_sales_2025_Q4.csv", "moj_sales_2026_Q1.csv", "moj_sales_2026_Q2.csv"]   # 2026 Q3: 1 Riyadh deed
ALIASES = {"الملك عبد الله": "الملك عبدالله", "الملك عبد العزيز": "الملك عبدالعزيز",   # build_riyadh_deals.ALIASES
           "الملك عبد الرحمن": "الملك عبدالرحمن", "اشبيليا": "إشبيلية", "غبيراء": "غبيرا",
           "الصفاء": "الصفا", "الشفاء": "الشفا"}            # + MOJ trailing-hamza spellings of polygon names
APT_MAX_AREA = 250          # MOJ has no type: area < 250 m2 -> apartment (2023 typed MOJ: apt p90 188 m2, plot p10 ~300)


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def clean(lo, hi):
    log = []
    parts = []
    for f in FILES:
        d = pd.read_csv(SRC / f, encoding="utf-8-sig", dtype=str, low_memory=False)
        d.columns = d.columns.str.strip()
        d["file"] = f
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    log.append(("all KSA rows, 4 files", len(d)))
    d = d[d["المدينة"].str.strip() == "الرياض"]
    log.append(("Riyadh city", len(d)))
    m = pd.DataFrame({"deal_ref": d["الرقم المرجعي للصفقة"].str.strip(),
                      "date": pd.to_datetime(d["تاريخ الصفقة ميلادي"].str.strip().str.replace("/", "-"), errors="coerce"),
                      "district_raw": d["المدينة / الحي"].str.split("/", n=1).str[-1].str.strip(),
                      "class_ar": d["تصنيف العقار"].str.strip(), "n_props": num(d["عدد العقارات"]),
                      "price_sar": num(d["السعر"]), "area_sqm": num(d["المساحة"]), "file": d["file"]})
    m = m[(m.date >= lo) & (m.date < hi)]
    log.append((f"dated {lo} .. before {hi}", len(m)))
    m = m.drop_duplicates("deal_ref")
    log.append(("dedupe by deal reference", len(m)))
    m = m[m.class_ar == "سكني"]
    log.append(("residential", len(m)))
    m = m.dropna(subset=["date", "price_sar", "area_sqm"])
    m = m[(m.price_sar > 0) & (m.area_sqm > 0)]
    m["psqm"] = m.price_sar / m.area_sqm
    m = m[m.psqm.between(300, 60_000) & (m.area_sqm >= 20) & (m.price_sar >= 50_000)]
    log.append(("numeric, sane (300-60k SAR/m2, area>=20, price>=50k)", len(m)))
    m = m[m.n_props == 1]
    log.append(("single-property deeds", len(m)))

    # districts -> THAMAN's polygons (what the API can place)
    polys = json.loads((REPO / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))["features"]
    from shapely.geometry import shape
    poly = {norm_district(f["properties"]["name_ar"]): f["properties"]["name_ar"] for f in polys if f["properties"].get("name_ar")}
    pt = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point() for f in polys
          if f["properties"].get("name_ar")}
    pts = {k: (p.y, p.x) for k, p in pt.items()}
    cen = pd.read_csv(REPO / "data/processed/district_centroids.csv", encoding="utf-8-sig")
    for r in cen.itertuples():                                # districts outside the polygon layer: THAMAN centroid
        k = norm_district(r.district_ar)
        if k not in poly:
            poly[k], pts[k] = r.district_ar, (r.district_lat, r.district_lon)
    alias = {norm_district(k): norm_district(v) for k, v in ALIASES.items()}
    m["dk"] = m.district_raw.map(norm_district).replace(alias)
    unmatched = m[~m.dk.isin(poly)].district_raw.value_counts()
    m = m[m.dk.isin(poly)].copy()
    m["district_ar"] = m.dk.map(poly)
    m["lat"], m["lon"] = m.dk.map(lambda k: pts[k][0]), m.dk.map(lambda k: pts[k][1])
    m["in_polygons"] = m.dk.isin(pt)
    log.append(("district matched to THAMAN districts (polygons + centroids)", len(m)))

    m["type"] = np.where(m.area_sqm < APT_MAX_AREA, "apartment", "plot_or_villa")
    m["psqm_r"] = m.psqm.round()
    m["bulk_n"] = m.groupby(["date", "dk", "type", "psqm_r"]).deal_ref.transform("size")
    m = m.drop_duplicates(["date", "dk", "type", "psqm_r"])        # bulk batch -> one deal (repo rule, L-23)
    log.append(("bulk deals collapsed to one (same day/district/type/SAR per m2)", len(m)))

    cell = m.groupby(["dk", "type"]).psqm
    rel, big = np.log(m.psqm / cell.transform("median")), cell.transform("size") >= 5
    q1 = rel.groupby([m.dk, m.type]).transform(lambda s: s.quantile(.25))
    q3 = rel.groupby([m.dk, m.type]).transform(lambda s: s.quantile(.75))
    keep = ~big | rel.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    out = m[~keep].copy()
    m = m[keep].copy()
    log.append(("IQR outliers per district x type dropped (cells >= 5)", len(m)))

    def tidy(x):
        x["q"] = x.date.dt.year * 10 + x.date.dt.quarter
        return x.sort_values(["date", "deal_ref"]).drop(columns=["psqm_r", "class_ar"])
    m, out = tidy(m), tidy(out)
    for k, v in log:
        print(f"{v:>9,}  {k}")
    print("unmatched districts (top):", unmatched.head(8).to_dict(), "| total rows", int(unmatched.sum()))
    return m, out


def main():
    parts = [clean(lo, hi) for lo, hi in BATCHES]
    m = pd.concat([a for a, _ in parts], ignore_index=True)
    m.to_csv(OUT, index=False, encoding="utf-8-sig")
    o = pd.concat([b for _, b in parts], ignore_index=True)
    o.to_csv(OUT_IQR, index=False, encoding="utf-8-sig")
    print(f"{len(o):,} IQR outliers -> {OUT_IQR.relative_to(REPO)} (scored and counted, not trained on; L-45)")
    print(f"{len(m):,} deeds -> {OUT.relative_to(REPO)} | by quarter:", m.q.value_counts().sort_index().to_dict(),
          "| by type:", m.type.value_counts().to_dict())


if __name__ == "__main__":
    main()
