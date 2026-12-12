"""
build_riyadh_deals.py
=====================
One clean table of Riyadh-city sale deeds, 2020 → latest:

  MOJ open data (open.data.gov.sa, quarterly, 2020 Q1 → 2025 Q1 for Riyadh city;
  after that Riyadh deeds moved to the Real Estate Registry and vanish from MOJ)
  + Suhail (api2.suhail.ai, Jun 2025 → latest, has property types).

Output: data/processed/riyadh_deals_2020_2026.csv
  source, deal_id, date, year, quarter, district_raw, district_key, district_ar,
  in_polygons, class (residential/commercial/agricultural/other),
  property_type (apartment/villa/plot/building/floor/mixed/other/unknown),
  n_props, price_sar, area_sqm, psqm, clean (bool: single property, 500–50k SAR/m²)

Run: python scripts/data_riyadh/build_riyadh_deals.py [new_data_dir]
"""
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[2]
NEW = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "new_data_2026-12-09"
OUT = BASE / "data" / "processed" / "riyadh_deals_2020_2026.csv"

CLASS = {"سكني": "residential", "تجاري": "commercial", "زراعي": "agricultural"}
TYPE_AR = [  # (substring, type) — first match wins
    ("شقة", "apartment"), ("فيلا", "villa"), ("فيلّا", "villa"), ("دور", "floor"),
    ("سكني/تجاري", "mixed"), ("مبنى", "building"), ("عمارة", "building"),
    ("قطعة أرض", "plot"), ("أرض", "plot"), ("ارض", "plot"),
]


# spelling variants seen in MOJ/Suhail → name used by our district lists
ALIASES = {"الملك عبد الله": "الملك عبدالله", "الملك عبد العزيز": "الملك عبدالعزيز",
           "الملك عبد الرحمن": "الملك عبدالرحمن", "اشبيليا": "إشبيلية", "غبيراء": "غبيرة"}


def norm(name: str) -> str:
    """Matching key for Arabic district names (spelling variants, 'حي' prefix)."""
    s = str(name or "").strip()
    s = re.sub(r"^\s*حي\s+", "", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    s = re.sub(r"[ً-ْ]", "", s)          # diacritics
    s = re.sub(r"\s+", " ", s).strip()
    return s


def ptype(v) -> str:
    v = str(v or "")
    for k, t in TYPE_AR:
        if k in v:
            return t
    return "other" if v and v != "nan" else "unknown"


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def load_moj() -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(NEW / "riyadh" / "moj_sales_official" / "moj_sales_*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False, dtype=str)
        d.columns = d.columns.str.strip()
        if "المدينة / الحي" in d:                      # standard layout
            d = d[d["المدينة"].str.strip() == "الرياض"]
            dist = d["المدينة / الحي"].str.split("/", n=1).str[-1]
            out = pd.DataFrame({"deal_id": d["الرقم المرجعي للصفقة"], "date": d["تاريخ الصفقة ميلادي"],
                                "district_raw": dist, "class_ar": d["تصنيف العقار"],
                                "type_ar": d.get("نوع العقار"), "n_props": d["عدد العقارات"],
                                "price_sar": d["السعر"], "area_sqm": d["المساحة"]})
        else:                                           # 2023 Q1 layout
            d = d[d["المدينة"].str.strip() == "الرياض"]
            out = pd.DataFrame({"deal_id": d["رقم مرجعي"], "date": d["التاريخ"], "district_raw": d["الحي"],
                                "class_ar": d["تصنيف العقار"], "type_ar": d["نوع العقار"],
                                "n_props": d["عدد العقارات"], "price_sar": d["السعر بالريال السعودي"],
                                "area_sqm": d["المساحة"]})
        out["source"] = "moj"
        parts.append(out)
    m = pd.concat(parts, ignore_index=True)
    m["date"] = pd.to_datetime(m["date"].str.strip().str.replace("/", "-"), errors="coerce")
    m["class"] = m["class_ar"].str.strip().map(CLASS).fillna("other")
    m["property_type"] = m["type_ar"].map(ptype) if m["type_ar"].notna().any() else "unknown"
    m.loc[m["type_ar"].isna(), "property_type"] = "unknown"
    return m


def load_suhail() -> pd.DataFrame:
    canon = BASE / "data" / "raw" / "suhail_riyadh_tx_combined.csv"     # kept by quarterly_refresh_riyadh.py
    s = pd.read_csv(canon if canon.exists() else NEW / "riyadh" / "suhail_riyadh_tx_combined_2025-06_2026-12.csv", dtype=str)
    s = s[s["province_name"].str.strip() == "الرياض"]
    lu = s["land_use"].fillna("")
    return pd.DataFrame({
        "source": "suhail", "deal_id": s["tx_number"] + "_" + s["parcel_no"].fillna(""),
        "date": pd.to_datetime(s["date"], errors="coerce"), "district_raw": s["district_ar"],
        "class": lu.map(lambda v: "commercial" if "تجار" in v and "سكن" not in v else
                        ("residential" if "سكن" in v else ("agricultural" if "زراع" in v else "other"))),
        "property_type": s["property_type"].map(ptype), "n_props": "1",
        "price_sar": s["price_sar"],
        # Suhail leaves totalArea empty but gives priceOfMeter → area = price / (SAR/m²)
        "area_sqm": num(s["area_sqm"]).fillna(num(s["price_sar"]) / num(s["psqm"]))})


def main():
    d = pd.concat([load_moj(), load_suhail()], ignore_index=True)
    for c in ("price_sar", "area_sqm", "n_props"):
        d[c] = num(d[c])
    d = d.dropna(subset=["date", "price_sar", "area_sqm"])
    d = d[(d.price_sar > 0) & (d.area_sqm > 0)]
    d["psqm"] = d.price_sar / d.area_sqm
    d["year"], d["quarter"] = d.date.dt.year, d.date.dt.quarter
    d["district_raw"] = d.district_raw.astype(str).str.strip()
    d["district_key"] = d.district_raw.map(norm)

    # canonical names: district polygons ∪ training districts ∪ district centroids
    proc = BASE / "data" / "processed"
    g = json.load(open(proc / "riyadh_district_polygons.geojson", encoding="utf-8"))
    poly = {norm(f["properties"]["name_ar"]): f["properties"]["name_ar"] for f in g["features"]
            if f["properties"].get("name_ar")}
    cent = pd.read_csv(proc / "district_centroids.csv", encoding="utf-8-sig")
    canon = {norm(n): n for n in cent["district_ar"].dropna()}
    feat = pd.read_csv(proc / "features_riyadh_v2.csv", encoding="utf-8-sig", usecols=["district_ar"])
    canon.update({norm(n): n for n in feat["district_ar"].dropna().unique()})
    canon.update(poly)
    d["district_key"] = d.district_key.replace({norm(k): norm(v) for k, v in ALIASES.items()})
    d["district_ar"] = d.district_key.map(canon).fillna(d.district_raw)
    d["in_polygons"] = d.district_key.isin(poly)
    d["known_district"] = d.district_key.isin(canon)
    loc = cent.assign(k=cent["district_ar"].map(norm)).drop_duplicates("k").set_index("k")
    d["district_lat"] = d.district_key.map(loc["district_lat"])
    d["district_lon"] = d.district_key.map(loc["district_lon"])

    d = d.drop_duplicates(subset=["source", "deal_id", "price_sar", "area_sqm"])
    d["clean"] = (d.n_props.fillna(1) == 1) & d.psqm.between(500, 50_000)
    cols = ["source", "deal_id", "date", "year", "quarter", "district_raw", "district_key", "district_ar",
            "in_polygons", "known_district", "district_lat", "district_lon", "class", "property_type", "n_props", "price_sar", "area_sqm", "psqm", "clean"]
    d = d.sort_values("date", kind="stable")[cols]
    d["date"] = d.date.dt.strftime("%Y-%m-%d")
    d.to_csv(OUT, index=False, encoding="utf-8-sig")

    print(f"Saved {len(d):,} deals → {OUT.relative_to(BASE)}")
    print(d.groupby("source").agg(n=("deal_id", "size"), first=("date", "min"), last=("date", "max")))
    print("clean:", d.clean.sum(), "| in polygons:", d.in_polygons.mean().round(3),
          "| known district:", d.known_district.mean().round(3), "| has lat/lon:", d.district_lat.notna().mean().round(3))
    print("types:", d.property_type.value_counts().to_dict())
    print("class:", d["class"].value_counts().to_dict())
    print("unknown top:", d[~d.known_district].district_raw.value_counts().head(12).to_dict())


if __name__ == "__main__":
    main()
