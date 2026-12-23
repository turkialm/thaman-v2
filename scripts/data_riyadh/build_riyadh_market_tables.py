"""
build_riyadh_market_tables.py
=============================
Tidy Riyadh market tables from the 2026-12-09 data pull (run build_riyadh_deals.py first).

Outputs (data/processed/):
  riyadh_rei.csv               GASTAT Real Estate Price Index (2023=100), quarterly from 2021:
                               Riyadh region index/QoQ/YoY + national index per property type
  riyadh_district_quarter.csv  district × quarter medians from individual MOJ deeds,
                               residential, clean rows only
  riyadh_typed_aggregates.csv  district × quarter × type aggregates in the training format
                               (old sales_riyadh_*.csv + REGA sales indicators 2024 Q1 → 2026 Q1)
  riyadh_rents_district.csv    REGA/Ejar rents, Riyadh city, district × type × quarter

Run: python scripts/data_riyadh/build_riyadh_market_tables.py [new_data_dir]
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_riyadh_deals import ALIASES, norm  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
NEW = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "new_data_2026-12-09"
PROC = BASE / "data" / "processed"
QAR = {"الأول": 1, "الاول": 1, "الثاني": 2, "الثانى": 2, "الثالث": 3, "الرابع": 4}
TYPE_EN = {"شقة": "apartment", "فيلا": "villa", "قطعة أرض-سكنى": "plot", "قطعة أرض": "plot",
           "عمارة": "building", "دور": "floor", "استديو": "studio", "دوبلاكس": "duplex",
           "محل": "shop", "مكتب": "office", "معرض تجاري": "showroom"}


def canon_names():
    cent = pd.read_csv(PROC / "district_centroids.csv", encoding="utf-8-sig")
    c = {norm(n): n for n in cent["district_ar"].dropna()}
    feat = pd.read_csv(PROC / "features_riyadh_v2.csv", encoding="utf-8-sig", usecols=["district_ar"])
    c.update({norm(n): n for n in feat["district_ar"].dropna().unique()})
    return c


def district(series, canon):
    k = series.astype(str).str.strip().map(norm).replace({norm(a): norm(b) for a, b in ALIASES.items()})
    return k.map(canon).fillna(series.astype(str).str.strip())


def series_block(x, row_label, col):
    """Index / QoQ / YoY columns starting at `col`, data rows after the header block."""
    rows = x[pd.to_numeric(x[0], errors="coerce").notna()]
    out = pd.DataFrame({"year": rows[0].astype(int),
                        "quarter": rows[1].astype(str).str.strip().map(lambda s: next((v for k, v in QAR.items() if k in s), None))})
    for i, name in enumerate(("index", "qoq", "yoy")):
        out[f"{row_label}_{name}"] = pd.to_numeric(rows[col + i], errors="coerce")
    return out


def build_rei():
    f = sorted(glob.glob(str(NEW / "riyadh" / "gastat_rei" / "REPI_*.xlsx")))[-1]   # latest has full history
    s3 = pd.read_excel(f, sheet_name="3", header=None)
    col = next(c for c in s3.columns if str(s3.iat[8, c]).strip() == "Riyadh")
    rei = series_block(s3, "riyadh", col)
    s2 = pd.read_excel(f, sheet_name="2", header=None)
    for c in s2.columns:
        label = str(s2.iat[10, c]).strip().lower().replace(" ", "_")
        if label in ("total_residential", "residential_plot", "villa", "apartment", "floor"):
            rei = rei.merge(series_block(s2, f"ksa_{label}", c), on=["year", "quarter"], how="left")
    rei = rei.dropna(subset=["quarter"]).astype({"quarter": int})
    rei.to_csv(PROC / "riyadh_rei.csv", index=False)
    print(f"riyadh_rei.csv: {len(rei)} quarters {rei.year.min()}Q{rei.quarter.iloc[0]}→{rei.year.max()}Q{rei.quarter.iloc[-1]} from {Path(f).name}")


def build_district_quarter():
    d = pd.read_csv(PROC / "riyadh_deals_2020_2026.csv", encoding="utf-8-sig", low_memory=False)
    # MOJ only: an older deals file can still hold Suhail rows (its terms forbid using its data; dropped 2026-12-18)
    d = d[(d.source == "moj") & d.clean & (d["class"] == "residential") & d.known_district]
    g = d.groupby(["district_ar", "year", "quarter"]).psqm
    out = pd.DataFrame({"n_deals": g.size(), "median_psqm": g.median(),
                        "p25_psqm": g.quantile(0.25), "p75_psqm": g.quantile(0.75)}).reset_index()
    out.to_csv(PROC / "riyadh_district_quarter.csv", index=False, encoding="utf-8-sig")
    print(f"riyadh_district_quarter.csv: {len(out):,} rows, {out.district_ar.nunique()} districts, "
          f"{out.year.min()}→{out.year.max()}")


def pick(d, *prefixes):
    """First column whose name starts with any prefix (layouts differ between years)."""
    for pre in prefixes:
        for i, c in enumerate(d.columns):
            if c.startswith(pre):
                col = d.iloc[:, i]
                return col if pre in ("نوع العقار", "النوع") else pd.to_numeric(col, errors="coerce")
    raise KeyError(prefixes)


def build_typed(canon):
    files = sorted(glob.glob(str(BASE / "data" / "raw" / "sales_riyadh_20*.csv"))) + \
        sorted(glob.glob(str(NEW / "riyadh" / "rega_riyadh" / "Sales_transaction_indicators_*.csv")))
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        d = d[d["المدينة"].astype(str).str.strip() == "الرياض"]
        if d.empty:
            continue
        # quarter: several files carry a numeric and a text "الربع" column
        qcols = [i for i, c in enumerate(d.columns) if c == "الربع"]
        q = next((pd.to_numeric(d.iloc[:, i], errors="coerce") for i in qcols
                  if pd.to_numeric(d.iloc[:, i], errors="coerce").notna().all()), None)
        has_district = "الحي" in d.columns
        parts.append(pd.DataFrame({
            "year": pd.to_numeric(d.iloc[:, 0], errors="coerce").astype(int).values,
            "quarter": q.astype(int).values,
            "level": "district" if has_district else "city",
            "district_ar": district(d["الحي"], canon).values if has_district else None,
            "type_ar": pick(d, "نوع العقار", "النوع").astype(str).str.strip().values,
            "deed_counts": pick(d, "عدد الصكوك", "عدد الصفقات").values,
            "total_price_sar": pick(d, "مجموع سعر العقار", "قيمة الصفقات", "مجموع قيم الصفقات").values,
            "area_sqm": pick(d, "المساحة M2", "مجموع المساحات").values,
            "avg_psqm": pick(d, "متوسط سعر المتر").values,
            "max_psqm": pick(d, "الحد الأعلى لسعر المتر", "أعلى متوسط سعر متر").values,
            "min_psqm": pick(d, "الحد الأدنى لسعر المتر", "أقل متوسط سعر متر").values,
            "source": Path(f).name}))
    t = pd.concat(parts, ignore_index=True)
    t["type_en"] = t.type_ar.map(TYPE_EN).fillna("other")
    # REGA re-publishes some quarters that old files already had → keep the newest file's row
    t = t.drop_duplicates(subset=["year", "quarter", "level", "district_ar", "type_ar"], keep="last")
    t.to_csv(PROC / "riyadh_typed_aggregates.csv", index=False, encoding="utf-8-sig")
    q = t.groupby(["year", "quarter", "level"]).size()
    print(f"riyadh_typed_aggregates.csv: {len(t):,} rows; quarters: " +
          ", ".join(f"{y}Q{k}/{lv[0]}:{n}" for (y, k, lv), n in q.items()))


def build_rents(canon):
    parts = []
    for f in sorted(glob.glob(str(NEW / "riyadh" / "rega_riyadh" / "Rental_indicators_in_Riyadh_region_*.csv"))):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d.columns = [" ".join(c.split()) for c in d.columns]
        d = d[d["المدينة"].astype(str).str.strip() == "الرياض"]
        parts.append(pd.DataFrame({
            "year": pd.to_numeric(d.iloc[:, 0], errors="coerce").astype(int).values,
            "quarter": pick(d, "الربع").astype(int).values,
            "district_ar": district(d["الحي"], canon).values,
            "type_ar": pick(d, "نوع العقار", "النوع").astype(str).str.strip().values,
            "class_ar": d[[c for c in d.columns if c.startswith("تصنيف") or c.startswith("الاستخدام")][0]].astype(str).str.strip().values,
            "n_contracts": pick(d, "عدد الصفقات", "عدد العقود").values,
            "avg_rent_sar": pick(d, "متوسط الايجار", "متوسط الإيجار").values,
            "avg_rent_psqm": pick(d, "متوسط الايجار لكل", "متوسط الإيجار لكل").values}))
    r = pd.concat(parts, ignore_index=True)
    r["type_en"] = r.type_ar.map(TYPE_EN).fillna("other")
    r.to_csv(PROC / "riyadh_rents_district.csv", index=False, encoding="utf-8-sig")
    print(f"riyadh_rents_district.csv: {len(r):,} rows, {r.district_ar.nunique()} districts, "
          f"{r.year.min()}Q{r.quarter.min()}→{r.year.max()}; types {r.type_en.value_counts().to_dict()}")


if __name__ == "__main__":
    canon = canon_names()
    build_rei()
    build_district_quarter()
    build_typed(canon)
    build_rents(canon)
