"""
quarterly_refresh_nyc.py
========================
FROZEN 2026-12-16: NYC is no longer refreshed (project focus is Saudi cities). Its training and
refresh inputs (PLUTO, Overture, feature builds, new rolling sales) were archived to the private HF
dataset Turki-Almurahhem/thaman-data-backup and deleted locally. The script refuses to run unless
--unfreeze is passed, after restoring those files.

One-command quarterly data refresh for NYC serving. The v22 model is frozen (no retrain); what goes
stale is the market layer around it: the apartment comparables, the market calibration, the ranges
and the sales heatmap.

  1. fetch     new Citywide Rolling Calendar Sales (data.cityofnewyork.us usep-8jbt) after the last
               sale in data/raw/sales_geocoded.csv (or --input a downloaded CSV)
  2. append    locate by PLUTO 26v3 (borough/block/lot -> coords, class, floors, FAR ...), NTA by
               point-in-polygon, dedup, append -> sales_geocoded.csv (backup .bak)
  3. condos    scripts/data_nyc/fix_nyc_condo_sales.py (condo unit lots are not in PLUTO)
  4. comps     scripts/serving_fits/build_nyc_unit_comps.py (apartment comparables + ranges)
  5. calib     score the last 12 months through the API with calibration off (raw), refit the
               borough x class offsets (out-of-time check: fit before today-4 months), then refit
               the NYC ranges with the new calibration on
  6. check     pytest; monitor before vs after; re-baseline (cases unchanged)
  7. prints    the deploy checklist (does not deploy)

No-op when no new sales. Never retrains the model.

  python scripts/refresh/quarterly_refresh_nyc.py [--skip-fetch] [--input FILE.csv] [--no-tests]
"""
import argparse
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SALES = ROOT / "data/raw/sales_geocoded.csv"
PLUTO = ROOT / "data/new_data_2026-12-09/nyc/pluto_26v3.csv"
SOCRATA = "https://data.cityofnewyork.us/resource/usep-8jbt.json"
PY = sys.executable
TRAIN_END = pd.Timestamp("2026-02-01")
# Socrata / CSV export names -> sales_geocoded names
RENAME = {"ease_ment": "easement", "building_class_at_time_of": "building_class_at_time_of_sale",
          "building_class_at_present": "building_class_at_present"}
NUM = ["residential_units", "commercial_units", "total_units", "land_square_feet", "gross_square_feet",
       "year_built", "sale_price", "block", "lot", "borough", "zip_code"]
KEY = ["bbl", "sale_date", "sale_price", "apartment_number"]


def run(*cmd):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-4:]
    print("   ", "\n    ".join(tail))
    if r.returncode:
        raise SystemExit(f"step failed: {' '.join(str(c) for c in cmd)}")
    return r.stdout


def fetch(after: pd.Timestamp) -> pd.DataFrame:
    import requests
    rows, off = [], 0
    while True:
        r = requests.get(SOCRATA, params={"$where": f"sale_date > '{after:%Y-%m-%dT%H:%M:%S}'",
                                          "$order": "sale_date", "$limit": 50000, "$offset": off},
                         headers={"User-Agent": "thaman-refresh"}, timeout=120)
        r.raise_for_status()
        page = r.json()
        rows += page
        if len(page) < 50000:
            break
        off += 50000
    print(f"  fetched {len(rows):,} sales after {after.date()}")
    return pd.DataFrame(rows)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.rename(columns=RENAME).copy()
    for c in NUM:
        if c in d:
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
    d["sale_date"] = pd.to_datetime(d.sale_date).dt.normalize()
    d["bbl"] = (d.borough * 1_000_000_000 + d.block * 10_000 + d.lot).astype("float64")
    for c in ("address", "apartment_number", "building_class_at_time_of_sale", "neighborhood"):
        if c in d:
            d[c] = d[c].astype("string").str.strip().replace("", pd.NA)
    return d


def locate(new: pd.DataFrame) -> pd.DataFrame:
    """PLUTO fields by BBL (what the 2022-24 geocoding carried), NTA by point-in-polygon."""
    cols = ["bbl", "zonedist1", "bldgclass", "numfloors", "yearbuilt", "latitude", "longitude", "cd", "council",
            "bct2020", "assessland", "assesstot", "builtfar", "residfar", "commfar", "facilfar"]
    p = pd.read_csv(PLUTO, low_memory=False, usecols=cols).drop_duplicates("bbl")
    p = p.rename(columns={"cd": "community_board", "council": "council_district"})
    p["census_tract_2020"] = pd.to_numeric(p.pop("bct2020"), errors="coerce") % 1_000_000
    m = new.drop(columns=[c for c in p.columns if c != "bbl" and c in new.columns]).merge(p, on="bbl", how="left")
    m["nta"] = np.nan
    ok = m.latitude.notna()
    if ok.any():
        from api.spatial import SpatialLookup
        sp = SpatialLookup()
        m.loc[ok, "nta"] = [sp._nta_for_point(a, b) for a, b in zip(m.loc[ok, "latitude"], m.loc[ok, "longitude"])]
    print(f"  located {int(ok.sum()):,}/{len(m):,} by PLUTO (rest: condo units -> step 3)")
    return m


def monitor():
    """Benchmark MedAPE through the local app (in-process, same as quarterly_refresh_riyadh)."""
    sys.path.insert(0, str(ROOT / "scripts" / "refresh"))
    from quarterly_refresh_riyadh import monitor_now
    cur, _ = monitor_now()
    return {k: v["medape_pct"] for k, v in cur.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="skip steps 1-3 (re-fit on the current file)")
    ap.add_argument("--input", help="a downloaded rolling-sales CSV instead of the Socrata API")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--unfreeze", action="store_true", help="run despite the 2026-12-16 NYC freeze")
    a = ap.parse_args()
    if not a.unfreeze:
        sys.exit("NYC is frozen since 2026-12-16 (Saudi focus). Restore the NYC files from "
                 "Turki-Almurahhem/thaman-data-backup and pass --unfreeze to refresh anyway.")
    today = pd.Timestamp(dt.date.today())

    before = monitor() if not a.no_tests else {}
    if not a.skip_fetch:
        cur = pd.read_csv(SALES, low_memory=False, parse_dates=["sale_date"])
        last = cur.sale_date.max()
        raw = pd.read_csv(a.input, low_memory=False) if a.input else fetch(last)
        if raw.empty:
            print("no new sales: nothing to do")
            return
        new = clean(raw)
        new = new[new.sale_date > last]
        new = new[~new.set_index(KEY).index.isin(cur.set_index(KEY).index)]
        if new.empty:
            print(f"no sales after {last.date()}: nothing to do")
            return
        new = locate(new)
        out = pd.concat([cur, new[[c for c in cur.columns if c in new.columns]]], ignore_index=True)
        shutil.copy(SALES, SALES.with_suffix(".csv.bak"))
        out.to_csv(SALES, index=False)
        print(f"  appended {len(new):,} sales {new.sale_date.min().date()} -> {new.sale_date.max().date()}")
        run(PY, "scripts/data_nyc/fix_nyc_condo_sales.py")

    run(PY, "scripts/serving_fits/build_nyc_unit_comps.py")
    # never before 2026-02-01: v22 trained on sales through 2026-01-31, so those are not unseen
    since = max(today - pd.DateOffset(months=12), TRAIN_END).strftime("%Y-%m-%d")
    split = (today - pd.DateOffset(months=4)).strftime("%Y-%m-%d")
    run(PY, "scripts/serving_fits/fit_conformal_nyc.py", "--since", since, "--raw")           # calibration off -> raw scores
    run(PY, "scripts/serving_fits/fit_nyc_market_calibration.py", "--split", split)
    run(PY, "scripts/serving_fits/fit_conformal_nyc.py", "--since", since)                   # ranges with the new calibration
    print(run(PY, "scripts/monitoring/backtest.py"))                                          # walk-forward, refit policies
    r = subprocess.run([PY, "scripts/monitoring/drift_report.py"], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout, "\n!! drift alert: read the report before deploying" if r.returncode else "")

    if not a.no_tests:
        run(PY, "-m", "pytest", "tests", "-q",   # L27 (local == hub) holds only after the hub upload
            "--deselect", "tests/test_ledger_guards.py::test_L27_local_files_match_the_hub_and_building_ties_prefer_evidence")
        after = monitor()
        run(PY, "scripts/monitoring/build_monitor_benchmark.py", "--rebaseline")
        print(f"\nmonitor MedAPE before {before} -> after {after}")
    print("""
deploy checklist (not done by this script):
  hub (HfApi.create_commit to Turki-Almurahhem/thaman-models): data/raw/sales_geocoded.csv
  then set HUB_REVISION in download_models.py to the new hub commit sha (the image bakes that revision)\n     and run scripts/deploy/hub_manifest.py (test L27: local files == hub)
  git: data/processed/{nyc_unit_comps.json, nyc_market_calibration.json, conformal_nyc.json,
       nyc_oot_2026_preds.csv, nyc_oot_2026_preds_raw.csv, monitor_benchmark.json}
  re-pin tests/test_regression.py only if a pin moved for a reason you can state
  then: git push hf hf-clean:main  (+ origin via commit-tree)""")


if __name__ == "__main__":
    main()
