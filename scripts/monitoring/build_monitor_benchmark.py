"""
build_monitor_benchmark.py
==========================
Fixed accuracy benchmark for scripts/monitoring/accuracy_monitor.py: real sales the models never trained on,
with the exact request body and the true price.

  NYC:    150 whole-property sales, Jul–Oct 2026 (sales_geocoded.csv; v22 trained before 2026)
  Riyadh: 150 MOJ open-data sale deeds of 2026 Q2 (v17 trained through 2025; scripts/data_riyadh/clean_moj_deeds.py),
          75 apartments + 75 residential plots (area rule), IAAO-trimmed, placed at their district's point
          (district_ok only). Until v16 these were Suhail deals in a local file (its terms forbid using its data).
          The served lag map holds 2026 Q2 cells built from these deeds, so read the number as a break detector.

Writes data/processed/monitor_benchmark.json. Baselines are taken from the local API at build time.

  python scripts/monitoring/build_monitor_benchmark.py [--rebaseline | --riyadh-only]
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/processed/monitor_benchmark.json"


def nyc_cases(n=150):
    d = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"])
    d = d[(d.sale_date >= "2026-07-01") & d.latitude.notna() & (d.gross_square_feet > 0) & d.bldgclass.notna()
          & d.sale_price.between(100_000, 30_000_000) & d.yearbuilt.between(1800, 2026) & (d.numfloors > 0)
          & d.apartment_number.isna() & ~d.address.str.contains(",", na=False)]
    d = d.groupby("borough", group_keys=False).apply(lambda g: g.sample(min(len(g), n // 5), random_state=1))
    return [{"body": {"latitude": r.latitude, "longitude": r.longitude, "gross_square_feet": float(r.gross_square_feet),
                      "building_age": int(2026 - r.yearbuilt), "bldgclass": r.bldgclass, "borough": int(r.borough),
                      "numfloors": float(r.numfloors), "residential_units": int(max(0 if pd.isna(r.residential_units) else r.residential_units, 0))},
             "true": float(r.sale_price), "group": f"borough {int(r.borough)}"} for r in d.itertuples()]


def nyc_unit_cases(n=150):
    """Co-op / condo apartment sales Jul 2026+ (residential unit classes), at the sale's location."""
    d = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"])
    c = d.bldgclass.fillna("").str.upper().str[:2]
    coop, condo = {"D0", "D4", "C6", "C8"}, {"R0", "R1", "R2", "R3", "R4", "R6", "R9", "RD", "RM", "RR"}
    d = d[(d.sale_date >= "2026-07-01") & d.latitude.notna() & c.isin(coop | condo) & d.sale_price.between(100_000, 30_000_000)]
    d = d.assign(fam=np.where(c.loc[d.index].isin(condo), "condo", "coop"))
    # skip bulk deeds (one total price on every unit) and give condos their real unit area (DOF roll),
    # which the API now uses
    d = d[d.groupby(["borough", "block", "sale_date", "sale_price"]).sale_price.transform("size") < 3]
    roll = ROOT / "data/raw/dof_condo_units/dof_condo_units_2026.csv"
    if roll.exists():
        r = pd.read_csv(roll).sort_values("period").drop_duplicates(["boro", "block", "lot"], keep="last")
        d = d.merge(r.rename(columns={"boro": "borough", "gross_sqft": "unit_sqft"})[["borough", "block", "lot", "unit_sqft"]],
                    on=["borough", "block", "lot"], how="left")
    else:
        d["unit_sqft"] = np.nan
    d = d.groupby(["borough", "fam"], group_keys=False).apply(lambda g: g.sample(min(len(g), n // 10), random_state=1))
    return [{"body": {"latitude": r.latitude, "longitude": r.longitude,
                      "gross_square_feet": float(r.unit_sqft) if r.fam == "condo" and 150 < (r.unit_sqft or 0) < 20000 else 900.0,
                      "building_age": 50,
                      "bldgclass": r.bldgclass, "borough": int(r.borough), "numfloors": 10.0, "residential_units": 1},
             "true": float(r.sale_price), "group": f"{r.fam} borough {int(r.borough)}"} for r in d.itertuples()]


def riyadh_cases(n=150):
    sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    import score_riyadh_deals_pit as PIT
    p = pd.read_csv(PIT.OUT, parse_dates=["date"], encoding="utf-8-sig")
    deeds = pd.read_csv(PIT.DEEDS, encoding="utf-8-sig", usecols=["deal_ref", "lat", "lon"])
    p = p[p.district_ok & (p.q == 20262)].merge(deeds, on="deal_ref", validate="1:1")
    half = p.date.dt.year * 2 + (p.date.dt.month > 6)
    cell = p.groupby([p.district_ar, p.ptype, half]).psqm
    rel, big = np.log(p.psqm / cell.transform("median")), cell.transform("size") >= 5
    q1, q3 = rel[big].quantile([0.25, 0.75])
    p = p[~big | rel.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))]
    p = p.sort_values("deal_ref")
    p = p.groupby("ptype", group_keys=False).apply(lambda g: g.sample(min(len(g), n // 2), random_state=1))
    return [{"body": {"latitude": float(r.lat), "longitude": float(r.lon), "property_type": r.ptype,
                      "area_sqm": round(float(r.area), 1)},
             "true": float(r.psqm), "group": r.ptype, "deal_ref": str(r.deal_ref)} for r in p.itertuples()]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebaseline", action="store_true",
                    help="keep the existing cases, only re-score the baseline (after an intended change)")
    ap.add_argument("--riyadh-only", action="store_true",
                    help="keep the NYC cases and baselines byte-for-byte, redraw the Riyadh cases and re-score them")
    a = ap.parse_args()
    from fastapi.testclient import TestClient
    import api.main as M
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    from accuracy_monitor import evaluate, load_benchmark
    if a.riyadh_only and OUT.exists():
        doc = load_benchmark()
        doc["riyadh"] = riyadh_cases()
        with TestClient(M.app) as c:
            doc["baseline"]["riyadh"] = evaluate(lambda path, body: c.post(path, json=body).json(),
                                                 {"riyadh": doc["riyadh"]})["riyadh"]
        OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"wrote {OUT.name}: {len(doc['riyadh'])} Riyadh cases; baseline {doc['baseline']['riyadh']}")
        return
    if a.rebaseline and OUT.exists():
        doc = load_benchmark()
        if "nyc_units" not in doc:
            doc["nyc_units"] = nyc_unit_cases()
        doc.setdefault("baseline_history", []).append({"until": date.today().isoformat(), "baseline": doc["baseline"]})
        doc["rebaselined"] = date.today().isoformat()
    else:
        doc = {"built": date.today().isoformat(), "nyc": nyc_cases(), "riyadh": riyadh_cases(), "nyc_units": nyc_unit_cases()}
    with TestClient(M.app) as c:
        doc["baseline"] = evaluate(lambda path, body: c.post(path, json=body).json(), doc)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT.name}: {len(doc['nyc'])} NYC + {len(doc['riyadh'])} Riyadh + {len(doc.get('nyc_units', []))} NYC apartment cases; "
          f"baseline {doc['baseline']}")


if __name__ == "__main__":
    main()
