"""
check_villas.py
===============
Villa accuracy check for the Riyadh model (the 2026 holdout had no villa deals).

  A. REGA official villa sales by district, 2025 Q1-Q3 (total value / total area, districts with
     >= 5 deals): model villa price at the district polygon point vs the district average. The model
     prices at today's date, so read the ratio against the city-level growth since 2025.
  C. REGA Q1 2026 Riyadh-city villa total (2,045 deals; the only villa sales after v14's 2025
     cutoff): model prices weighted by each district's 2025 villa sales area vs the city average.
  (Suhail has only 4 Riyadh-city villa deals in 2026, too few to use.)
  B. Haraj listings (Dec 2026, asking prices, own lat/lon and area). Asking prices sit above sale
     prices, so the asking premium is measured on apartments and plots (types the model is checked
     on against deals) and villas are compared with that premium.

  python scripts/data_riyadh/check_villas.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NEWD = ROOT / "data/new_data_2026-12-09/riyadh"
OUT = ROOT / "data/processed/villa_check.csv"
EN = {"apartment": "شقة", "villa": "فيلا", "land": "قطعة أرض-سكنى", "residential_plot": "قطعة أرض-سكنى", "plot": "قطعة أرض-سكنى"}


def main():
    from shapely.geometry import shape
    from api.riyadh_market import norm_district
    from fastapi.testclient import TestClient
    import api.main as M
    gj = json.loads((ROOT / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
    pts = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]).representative_point() for f in gj["features"]}
    reg = []
    for f in sorted((NEWD / "rega_riyadh").glob("Sales_transaction_indicators_in_Riyadh_*2025.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        cols = list(d.columns)          # 2025 files: year, q, q-name, region, city, district, type, use, n, value, area, ...
        d = d.rename(columns={cols[4]: "city", cols[5]: "district", cols[6]: "ptype", cols[8]: "n", cols[9]: "value", cols[10]: "area"})
        reg.append(d[(d.city == "الرياض") & (d.ptype == "فيلا")][["district", "n", "value", "area"]])
    reg = pd.concat(reg)
    for c in ("n", "value", "area"):
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    a = reg.groupby("district").sum().reset_index()
    a["d"] = a.district.map(norm_district)
    a = a[a.d.isin(pts) & (a.n >= 5)]
    a["actual"] = a.value / a.area
    city2025 = reg.value.sum() / reg.area.sum()
    h = pd.read_csv(NEWD / "saudi_listings_haraj_20261209.csv", low_memory=False)
    h["ptype"] = h.property_type_en.str.lower().map(EN)
    h = h[h.ptype.notna() & h.lat.between(24.3, 25.2) & h.lon.between(46.3, 47.1) & h.area_sqm.between(60, 3000)
          & h.price_per_sqm.between(300, 40000)]
    rows = []

    class _NoShap:
        def explain_row(self, x):
            return np.zeros(x.shape[1]), 0.0
    with TestClient(M.app) as c:
        for k in ("_riyadh_shap_explainer", "_nyc_shap_explainer"):
            if hasattr(M._scorer, k):
                setattr(M._scorer, k, _NoShap())

        def pred(lat, lon, t, area):
            r = c.post("/predict/riyadh", json={"latitude": lat, "longitude": lon, "property_type": t, "area_sqm": float(area)})
            j = r.json() if r.status_code == 200 else {}
            return j.get("predicted_price_sqm"), j.get("confidence_low_sqm"), j.get("confidence_high_sqm")
        for r in a.itertuples():
            p = pts[r.d]
            pr, lo, hi = pred(p.y, p.x, "فيلا", float(np.clip(r.area / r.n, 250, 1200)))
            rows.append(dict(src="A-rega-2025", ptype="villa", district=r.district, area=r.area / r.n, actual=r.actual,
                             pred=pr, lo=lo, hi=hi, n=r.n, w_area=r.area))
        for r in h.itertuples():
            pr, lo, hi = pred(r.lat, r.lon, r.ptype, r.area_sqm)
            rows.append(dict(src="B-haraj-asking", ptype={"شقة": "apartment", "فيلا": "villa"}.get(r.ptype, "plot"),
                             district=r.district, area=r.area_sqm, actual=r.price_per_sqm, pred=pr, lo=lo, hi=hi))
    df = pd.DataFrame(rows).dropna(subset=["pred"])
    df["ratio"] = df.pred / df.actual
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(df)} rows)\n")
    A = df[df.src == "A-rega-2025"]
    lr = np.log(A.ratio)
    print(f"A  REGA 2025 district villa averages (n={len(A)} districts, {int(A.n.sum())} deals): pred/actual median "
          f"{np.exp(lr.median()):.2f}, MedAPE {np.median(np.abs(A.ratio - 1)):.1%}, within ±25% {np.mean(np.abs(lr) < np.log(1.25)):.0%}, "
          f"district avg inside range {np.mean((A.lo <= A.actual) & (A.actual <= A.hi)):.0%}; corr(log) {np.corrcoef(np.log(A.pred), np.log(A.actual))[0, 1]:.2f}")
    wm = float((A.pred * A.w_area).sum() / A.w_area.sum())
    print(f"C  city villa SAR/m2: REGA 2025 Q1-Q3 {city2025:,.0f} -> Q4 2025 4,364 -> Q1 2026 4,460 (2,045 deals; value/area). "
          f"Model today, weighted by 2025 villa sales area: {wm:,.0f} ({wm / 4460 - 1:+.0%} vs Q1 2026)")
    B = df[df.src == "B-haraj-asking"]
    print("B  Haraj asking (pred/asking median; asking premium implied = 1/ratio):")
    for t, g in B.groupby("ptype"):
        rr = np.exp(np.log(g.ratio).median())
        print(f"   {t:9} n={len(g):3}  pred/asking {rr:.2f}  (asking ≈ {1 / rr - 1:+.0%} over model)  IQR {g.ratio.quantile(.25):.2f}–{g.ratio.quantile(.75):.2f}")


if __name__ == "__main__":
    main()
