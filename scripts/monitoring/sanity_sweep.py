"""
sanity_sweep.py
===============
Random-property sanity check of both cities' live predictions against the training data.

  R-random : random point inside a random Riyadh district polygon, random type, area drawn from real
             deals of that type -> compare with that district x type's recent median price/m2
             (training cells 2025-26: REGA indicators + MOJ deed cells; falls back to the training table's latest year).
  R-train  : random rows of the Riyadh training table (district x type x quarter medians, 2023+),
             served at the district's polygon point -> compare with their own target.
  N-train  : random whole-building sales from the NYC training table (A/B/C/S classes, 2023+), real
             inputs -> compare with the sale price and with the NTA's median price/sqft x area.
  N-random : random point inside a random NYC residential NTA, standard 1,800 sqft 2-floor 1-family
             (A1, age 60) -> compare with that NTA's training median 1-family price/sqft x 1,800.

Writes data/processed/sanity_sweep.csv and prints a summary. SHAP is stubbed (does not change prices).

  python scripts/monitoring/sanity_sweep.py [--n 150] [--seed 7]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/processed/sanity_sweep.csv"
TYPES = {"شقة": "apartment", "فيلا": "villa", "قطعة أرض-سكنى": "plot", "عمارة": "building"}
EN2AR = {"apartment": "شقة", "villa": "فيلا", "residential_plot": "قطعة أرض-سكنى", "building": "عمارة"}
FLAG = {"is_apartment": "شقة", "is_villa": "فيلا", "is_residential_plot": "قطعة أرض-سكنى", "is_building": "عمارة"}


def random_point(poly, rng):
    minx, miny, maxx, maxy = poly.bounds
    from shapely.geometry import Point
    for _ in range(200):
        p = Point(rng.uniform(minx, maxx), rng.uniform(miny, maxy))
        if poly.contains(p):
            return p
    return poly.representative_point()


def riyadh_sets(n, rng):
    from shapely.geometry import shape
    from api.riyadh_market import norm_district
    gj = json.loads((ROOT / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
    polys = {norm_district(f["properties"]["name_ar"]): shape(f["geometry"]) for f in gj["features"]}
    rec = pd.read_csv(ROOT / "data/processed/riyadh_district_type_quarter_medians.csv", encoding="utf-8-sig")
    rec = rec[rec.quarter_id >= 20251]                     # recent cells (the table spans 2018-26)
    rec["ptype"] = rec[list(FLAG)].idxmax(axis=1).map(FLAG)
    rec["d"] = rec.district_ar.map(norm_district)
    tr = pd.read_csv(ROOT / "data/processed/features_riyadh_v2.csv", encoding="utf-8-sig",
                     usecols=["district_ar", "year", "quarter_id", "sale_price_sar_sqm"] + list(FLAG))
    tr["ptype"] = tr[list(FLAG)].idxmax(axis=1).map(FLAG)
    tr["d"] = tr.district_ar.map(norm_district)
    deals = pd.read_csv(ROOT / "data/processed/riyadh_moj_deeds.csv", encoding="utf-8-sig").rename(columns={"area_sqm": "area"})
    deals["ptype"] = deals.type.map({"apartment": "apartment", "plot_or_villa": "residential_plot"})   # MOJ open deeds
    ref_rec = rec.groupby(["d", "ptype"]).y_true_psqm.agg(["median", "size"])
    last = tr[tr.year == tr.groupby(["d", "ptype"]).year.transform("max")]
    ref_tr = last.groupby(["d", "ptype"]).sale_price_sar_sqm.median()
    city = rec.groupby("ptype").y_true_psqm.median()
    out = []
    known = [d for d in polys if d in set(tr.d)]
    for _ in range(n):
        d = known[rng.integers(len(known))]
        t = rng.choice(list(TYPES), p=[0.35, 0.25, 0.3, 0.1])
        p = random_point(polys[d], rng)
        a = deals[deals.ptype.map(EN2AR).fillna(deals.ptype) == t].area
        area = float(a.iloc[rng.integers(len(a))]) if len(a) else float(rng.choice([300, 360, 400, 450, 500, 625]))  # villa: no deals; common plot sizes
        if (d, t) in ref_rec.index:
            ref, src = float(ref_rec.loc[(d, t), "median"]), "latest district cell median"
        elif (d, t) in ref_tr.index:
            ref, src = float(ref_tr.loc[(d, t)]), "training latest-year median"
        else:
            ref, src = float(city[t]), "city type median"
        out.append(dict(set="R-random", city="riyadh", where=d, ptype=TYPES[t], ref=ref, ref_src=src,
                        body={"latitude": p.y, "longitude": p.x, "property_type": t, "area_sqm": round(area, 1)}))
    t2 = tr[(tr.year >= 2023) & tr.d.isin(polys)]
    for r in t2.sample(min(n, len(t2)), random_state=int(rng.integers(1e9))).itertuples():
        c = polys[r.d].representative_point()
        out.append(dict(set="R-train", city="riyadh", where=r.d, ptype=TYPES[r.ptype], ref=float(r.sale_price_sar_sqm),
                        ref_src=f"own training target {r.quarter_id}",
                        body={"latitude": c.y, "longitude": c.x, "property_type": r.ptype, "area_sqm": 300.0}))
    return out


def nyc_sets(n, rng):
    from shapely.geometry import shape
    f = pd.read_csv(ROOT / "data/processed/features_v7.csv", low_memory=False,
                    usecols=["latitude", "longitude", "ntacode", "sale_date", "sale_price", "gross_square_feet",
                             "building_age", "numfloors", "residential_units", "bldgclass", "borough"],
                    parse_dates=["sale_date"])
    f = f[(f.gross_square_feet > 0) & f.sale_price.between(100_000, 30_000_000) & f.latitude.notna()]
    f["psf"] = f.sale_price / f.gross_square_feet
    whole = f[f.bldgclass.str[0].isin(list("ABCS")) & (f.gross_square_feet < 20_000)]
    nta_psf = whole.groupby("ntacode").psf.median()
    out = []
    s = whole[whole.sale_date >= "2023-01-01"]
    for r in s.sample(n, random_state=int(rng.integers(1e9))).itertuples():
        out.append(dict(set="N-train", city="nyc", where=r.ntacode, ptype=r.bldgclass, ref=float(r.sale_price),
                        ref2=float(nta_psf.get(r.ntacode, np.nan) * r.gross_square_feet), ref_src="own sale price",
                        body={"latitude": r.latitude, "longitude": r.longitude, "gross_square_feet": float(r.gross_square_feet),
                              "building_age": int(max(r.building_age, 0)), "bldgclass": r.bldgclass, "borough": int(r.borough),
                              "numfloors": float(max(r.numfloors, 1)), "residential_units": int(max(r.residential_units, 0))}))
    a = f[f.bldgclass.str[0].eq("A")]
    a_psf = a.groupby("ntacode").agg(psf=("psf", "median"), k=("psf", "size"), b=("borough", "first"))
    a_psf = a_psf[a_psf.k >= 30]
    gj = json.loads((ROOT / "data/raw/nta_boundaries.geojson").read_text()) if (ROOT / "data/raw/nta_boundaries.geojson").exists() \
        else json.loads(next(ROOT.glob("data/**/nta*.geojson")).read_text())
    polys = {}
    for ft in gj["features"]:
        pr = ft["properties"]
        code = pr.get("nta2020") or pr.get("ntacode")
        if code in a_psf.index:
            polys[code] = shape(ft["geometry"])
    codes = list(polys)
    for _ in range(n):
        c = codes[rng.integers(len(codes))]
        p = random_point(polys[c], rng)
        out.append(dict(set="N-random", city="nyc", where=c, ptype="A1", ref=float(a_psf.loc[c, "psf"] * 1800),
                        ref_src="NTA 1-family median $/sqft x 1800",
                        body={"latitude": p.y, "longitude": p.x, "gross_square_feet": 1800.0, "building_age": 60,
                              "bldgclass": "A1", "borough": int(a_psf.loc[c, "b"]), "numfloors": 2.0, "residential_units": 1}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cases = riyadh_sets(a.n, rng) + nyc_sets(a.n, rng)
    from fastapi.testclient import TestClient
    import api.main as M

    class _NoShap:
        def explain_row(self, x):
            return np.zeros(x.shape[1]), 0.0
    rows = []
    with TestClient(M.app) as c:
        M._scorer._nyc_shap_explainer = _NoShap()
        for k in ("_riyadh_shap_explainer",):
            if hasattr(M._scorer, k):
                setattr(M._scorer, k, _NoShap())
        for cs in cases:
            path = "/predict/riyadh" if cs["city"] == "riyadh" else "/predict"
            r = c.post(path, json=cs["body"])
            j = r.json() if r.status_code == 200 else {}
            pred = j.get("predicted_price_sqm") if cs["city"] == "riyadh" else j.get("predicted_price")
            lo = j.get("confidence_low_sqm") if cs["city"] == "riyadh" else j.get("confidence_low")
            hi = j.get("confidence_high_sqm") if cs["city"] == "riyadh" else j.get("confidence_high")
            rows.append({**{k: v for k, v in cs.items() if k != "body"}, **cs["body"], "status": r.status_code,
                         "pred": pred, "lo": lo, "hi": hi,
                         "resolved": j.get("district_ar") or j.get("district") or j.get("nta_code")})
    df = pd.DataFrame(rows)
    df["ratio"] = df.pred / df.ref
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(df)} predictions, {int((df.status != 200).sum())} failed)\n")
    for s, g in df.groupby("set", sort=False):
        g = g[g.status == 200]
        lr = np.log(g.ratio)
        print(f"{s:9} n={len(g):3}  median pred/ref {np.exp(lr.median()):.2f}  MedAPE {np.median(np.abs(g.ratio - 1)):.1%}  "
              f"within ±25% {np.mean(np.abs(lr) < np.log(1.25)):.0%}  within ±50% {np.mean(np.abs(lr) < np.log(1.5)):.0%}  "
              f"ref inside range {np.mean((g.lo <= g.ref) & (g.ref <= g.hi)):.0%}")
        if "ref2" in g and g.ref2.notna().any():
            r2 = g.pred / g.ref2
            print(f"{'':9} vs NTA median $/sqft x area: median {r2.median():.2f}, MedAPE {np.median(np.abs(r2 - 1)):.1%}")
        _ = g.groupby("ptype").ratio.agg(lambda x: f"{np.exp(np.log(x).median()):.2f} (n={len(x)})")
        if g.city.iloc[0] == "riyadh" or s == "N-train":
            key = g.ptype if g.city.iloc[0] == "riyadh" else g.ptype.str[0]
            print(f"{'':9} by type: " + str(g.groupby(key).ratio.agg(lambda x: f"{np.exp(np.log(x).median()):.2f}/n{len(x)}").to_dict()))
    print()


if __name__ == "__main__":
    main()
