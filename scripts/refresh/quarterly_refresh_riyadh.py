"""
quarterly_refresh_riyadh.py
===========================
Quarterly refresh of Riyadh serving from open data only (v17, no retrain). Until v16 this scraped Suhail
deals; Suhail's terms forbid using its data without written consent, so that step is gone (2026-12-18).

Open sources and what they still deliver:
  * MOJ sale deeds (open.data.gov.sa, quarterly files in data/new_data_2026-12-09/riyadh/moj_sales_official):
    Riyadh city thins out after 2025 Q1 and stops after 2026 Q2 (deeds moved to the Real Estate Registry).
  * REGA sales indicators (district x type): district level ends 2025 Q3 in our pull; newer quarters need
    a manual download or the data request in docs/data_requests/.
So the price lags cannot move past 2026 Q2 until a new open typed source arrives; /health data_freshness and
the weekly monitor will flag them from 2027 Q1. New cells reach serving through a retrain
(train_riyadh_stack.py, then refresh_riyadh_serving_lags.py --cells-from <run>/df.pkl).

What this script redoes from the files on disk (no network):
  1. deeds   clean_moj_deeds.py -> data/processed/riyadh_moj_deeds.csv (add a batch there for a new MOJ quarter)
  2. market  build_riyadh_deals.py -> district x quarter table -> riyadh_market.json -> district features -> map layer
  3. fits    point-in-time deed scores -> size adjustment -> ranges -> district typical error
             -> GASTAT Riyadh index roll-forward (drop the newest REPI_YYYY_Qn.xlsx into .../gastat_rei first)
  4. check   backtest, drift report, pytest, monitor before vs after; then re-baseline it (cases unchanged)
  5. prints  the deploy checklist (does not deploy)

  python scripts/refresh/quarterly_refresh_riyadh.py [--no-tests]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run(*cmd, env=None):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True, env={**os.environ, **(env or {})})


def monitor_now():
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    from accuracy_monitor import load_benchmark
    bench = load_benchmark()
    code = ("import json,sys; sys.path.insert(0,'scripts/monitoring'); from fastapi.testclient import TestClient; import api.main as M;"
            "from accuracy_monitor import evaluate, load_benchmark; b=load_benchmark();"
            "c=TestClient(M.app); c.__enter__(); print('RESULT'+json.dumps(evaluate(lambda p,x: c.post(p,json=x).json(), b)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return json.loads(out.split("RESULT", 1)[1].strip().splitlines()[0]), bench["baseline"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tests", action="store_true")
    a = ap.parse_args()
    before, base = monitor_now()
    run("scripts/data_riyadh/clean_moj_deeds.py")
    run("scripts/data_riyadh/build_riyadh_deals.py")
    run("-c", "import sys; sys.argv=['x']; sys.path.insert(0, 'scripts/data_riyadh'); "
              "import build_riyadh_market_tables as T; T.build_district_quarter()")
    run("scripts/data_riyadh/build_riyadh_market_json.py")
    run("scripts/data_riyadh/build_riyadh_new_features.py")
    run("scripts/data_riyadh/enrich_district_polygons_market.py")
    run("scripts/serving_fits/score_riyadh_deals_pit.py")
    run("scripts/serving_fits/fit_riyadh_size_adjustment.py")
    run("scripts/serving_fits/fit_conformal_riyadh.py")
    run("scripts/serving_fits/fit_riyadh_district_medape.py")
    run("scripts/serving_fits/build_riyadh_index_rollforward.py")
    run("scripts/monitoring/backtest.py")
    subprocess.run([sys.executable, "scripts/monitoring/drift_report.py"], cwd=ROOT)   # exit 1 = drift alert: read it
    if not a.no_tests:
        subprocess.run([sys.executable, "-m", "pytest", "tests", "-q",    # L27 (local == hub) holds only after the hub upload
                        "--deselect", "tests/test_ledger_guards.py::test_L27_local_files_match_the_hub_and_building_ties_prefer_evidence"],
                       cwd=ROOT, check=True)
    after, _ = monitor_now()
    print("\n[monitor] Riyadh  baseline {b}  before {x}  after {y}".format(
        b=base["riyadh"], x=before["riyadh"], y=after["riyadh"]))
    if after["riyadh"]["medape_pct"] > before["riyadh"]["medape_pct"] + 3 or after["riyadh"]["failed"]:
        print("!! Riyadh benchmark got worse by > 3 pp after the refresh: inspect before deploying. Baseline NOT updated.")
        sys.exit(1)
    run("scripts/monitoring/build_monitor_benchmark.py", "--rebaseline")
    print("""
Refresh done. Deploy checklist (not done automatically):
  1. hub: upload models/riyadh_meta.json if it changed (fit_riyadh_district_medape.py writes it), set HUB_REVISION
     in download_models.py to the new hub commit sha and run scripts/deploy/hub_manifest.py (test L27)
  2. git add data/processed/riyadh_moj_deeds.csv data/processed/riyadh_moj_pit_preds_raw.csv \\
             data/processed/riyadh_size_adjustment.json data/processed/conformal_riyadh.json \\
             data/processed/riyadh_market.json data/processed/riyadh_district_quarter.csv \\
             data/processed/riyadh_district_polygons.geojson data/processed/riyadh_index_rollforward.json \\
             data/processed/monitor_benchmark.json && git commit
  3. push HF + origin; check /health""")


if __name__ == "__main__":
    main()
