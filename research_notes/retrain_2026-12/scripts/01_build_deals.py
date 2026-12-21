"""
01_build_deals.py — one deal-level table of Riyadh-city sale deeds with a type label where one exists.

On the Mac (preferred): reads the repo's own table data/processed/riyadh_deals_2020_2026.csv
(built by scripts/data_riyadh/build_riyadh_deals.py from the official MOJ open-data files).
Elsewhere: builds the same thing from a folder of MOJ quarterly CSVs.
v17 (no Suhail, 2026-12-18): MOJ open deeds only. Any non-MOJ row is dropped and the run fails if one is left.

  python 01_build_deals.py --repo ~/Desktop/THAMAN/thaman-nosuhail-wt --out work/deals.csv.gz
  python 01_build_deals.py --moj-dir DIR --centroids FILE --out work/deals.csv.gz

label: plot / apartment / built / other, or '' when the source has no type (MOJ outside 2023 Q1-Q3).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd

from common import ALIAS_KEYS, norm, quarter_id, raw_type_to_class, region_of

REPO_TYPE = {"apartment": "apartment", "villa": "built", "building": "built", "floor": "built",
             "plot": "plot", "mixed": "other", "other": "other", "unknown": ""}
CLASS = {"سكني": "residential", "تجاري": "commercial", "زراعي": "agricultural"}


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def from_repo(repo: Path) -> pd.DataFrame:
    f = repo / "data" / "processed" / "riyadh_deals_2020_2026.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found: run  python scripts/data_riyadh/build_riyadh_deals.py  in the repo first")
    d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
    d = d[d["source"] == "moj"].copy()                      # MOJ open deeds only
    d["label"] = d["property_type"].map(REPO_TYPE).fillna("")
    d = d.rename(columns={"price_sar": "price", "area_sqm": "area", "district_lat": "lat", "district_lon": "lon",
                          "class": "cls"})
    return d


def load_moj(moj_dir: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(moj_dir / "*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig", low_memory=False, dtype=str)
        d.columns = d.columns.str.strip()
        if "المدينة / الحي" in d:
            d = d[d["المدينة"].str.strip() == "الرياض"]
            out = pd.DataFrame({"deal_id": d["الرقم المرجعي للصفقة"], "date": d["تاريخ الصفقة ميلادي"],
                                "district_raw": d["المدينة / الحي"].str.split("/", n=1).str[-1],
                                "class_ar": d["تصنيف العقار"], "type_ar": d.get("نوع العقار"),
                                "n_props": d["عدد العقارات"], "price": d.get("السعر"), "area": d["المساحة"]})
        elif "الحي" in d:
            d = d[d["المدينة"].str.strip() == "الرياض"]
            out = pd.DataFrame({"deal_id": d["رقم مرجعي"], "date": d["التاريخ"], "district_raw": d["الحي"],
                                "class_ar": d["تصنيف العقار"], "type_ar": d["نوع العقار"],
                                "n_props": d["عدد العقارات"], "price": d["السعر بالريال السعودي"],
                                "area": d["المساحة"]})
        else:
            print("  skip (unknown layout):", Path(f).name)
            continue
        out["source"] = "moj"
        parts.append(out)
    m = pd.concat(parts, ignore_index=True)
    m["date"] = pd.to_datetime(m["date"].str.strip().str.replace("/", "-"), errors="coerce", format="mixed")
    m["cls"] = m["class_ar"].str.strip().map(CLASS).fillna("other")
    m["label"] = m["type_ar"].map(raw_type_to_class).fillna("") if "type_ar" in m else ""
    return m


def from_files(moj_dir: Path, centroids: Path) -> pd.DataFrame:
    d = load_moj(moj_dir)
    d["district_key"] = d.district_raw.astype(str).map(norm).replace(ALIAS_KEYS)
    cent = pd.read_csv(centroids, encoding="utf-8-sig")
    loc = cent.assign(k=cent["district_ar"].map(norm)).drop_duplicates("k").set_index("k")
    d["district_ar"] = d.district_key.map(loc["district_ar"]).fillna(d.district_raw.astype(str).str.strip())
    d["lat"] = d.district_key.map(loc["district_lat"])
    d["lon"] = d.district_key.map(loc["district_lon"])
    return d


def finish(d: pd.DataFrame) -> pd.DataFrame:
    for c in ("price", "area", "n_props"):
        d[c] = num(d[c])
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["date", "price", "area"])
    d = d[(d.price > 0) & (d.area > 0)].copy()
    d["psqm"] = d.price / d.area
    d["quarter_id"] = quarter_id(d["date"])
    d["region"] = region_of(d["lat"], d["lon"])
    d["label"] = d["label"].fillna("")
    d = d.drop_duplicates(subset=["source", "deal_id", "price", "area"])
    d["clean"] = (d.n_props.fillna(1) == 1) & d.psqm.between(100, 60_000) & (d.cls != "agricultural")
    cols = ["source", "deal_id", "date", "quarter_id", "district_ar", "lat", "lon", "region", "cls",
            "n_props", "price", "area", "psqm", "label", "clean"]
    return d[cols].sort_values("date", kind="stable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--moj-dir", type=Path)
    ap.add_argument("--centroids", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = from_repo(a.repo) if a.repo else from_files(a.moj_dir, a.centroids)
    d = finish(d)
    assert set(d.source) == {"moj"}, set(d.source)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"saved {len(d):,} deals → {a.out}")
    print(d.groupby("source").agg(n=("deal_id", "size"), first=("date", "min"), last=("date", "max")).to_string())
    print("labels:", d.label.replace("", "(none)").value_counts().to_dict())
    print("with lat/lon:", round(d.lat.notna().mean(), 3), "| clean:", int(d.clean.sum()))


if __name__ == "__main__":
    main()
