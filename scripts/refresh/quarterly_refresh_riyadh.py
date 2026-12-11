"""
quarterly_refresh_riyadh.py
===========================
One-command quarterly data refresh for Riyadh serving (no retrain). The model's #1 input is last
quarter's district x type price; without this it goes stale every quarter (/health data_freshness,
weekly monitor alerts at > 2 quarters).

  1. fetch   Suhail deals (the API serves ~12 months) and merge into the canonical history
             data/raw/suhail_riyadh_tx_combined.csv (dedup on tx_number + parcel + date)
  2. medians district x type x quarter rows from 2025 Q4 on, with the trainer's exact rule
             (train_riyadh_stack.py: Riyadh province, type map, 500-50,000 SAR/m2, median, >= 3 deeds,
             training districts) -> data/processed/riyadh_district_type_quarter_medians.csv
             (reproduces the v14 rows exactly: 601/601). A quarter is used once 45 days of it have passed.
  3. lags    scripts/serving_fits/refresh_riyadh_serving_lags.py -> models/riyadh_meta.json
  4. market  build_riyadh_deals.py -> build_riyadh_market_json.py; aggregate_suhail_quarterly.py (map layer)
  5. ranges  fit_conformal_riyadh.py (calibrate on deals older than 6 months, test on the last 6)
  6. check   pytest; monitor benchmark before vs after; then re-baseline it (cases unchanged)
  7. prints  the deploy checklist (does not deploy)

  python scripts/refresh/quarterly_refresh_riyadh.py [--skip-fetch] [--no-tests]
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CANON = ROOT / "data/raw/suhail_riyadh_tx_combined.csv"
SEED = ROOT / "data/new_data_2026-12-09/riyadh/suhail_riyadh_tx_combined_2025-06_2026-12.csv"
MEDIANS = ROOT / "data/processed/riyadh_district_type_quarter_medians.csv"
TYPE_MAP = {"شقة": "شقة", "فيلا": "فيلا", "مبنى سكني": "عمارة", "قطعة أرض": "قطعة أرض-سكنى", "أرض فضاء": "قطعة أرض-سكنى"}
FLAGS = {"شقة": "is_apartment", "فيلا": "is_villa", "قطعة أرض-سكنى": "is_residential_plot", "عمارة": "is_building"}
FIRST_SUHAIL_Q = 20254          # earlier quarters come from the trainer's base table (MOJ), kept as is
KEY = ["tx_number", "parcel_no", "date"]


def run(*cmd, env=None):
    print(f"\n$ {' '.join(map(str, cmd))}", flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True, env={**os.environ, **(env or {})})


def step_fetch(skip):
    hist = pd.read_csv(CANON if CANON.exists() else SEED, dtype=str)
    n0 = len(hist)
    if not skip:
        out = Path(tempfile.mkdtemp(prefix="suhail_fetch_", dir=ROOT / "data/raw"))
        run("scripts/data_riyadh/fetch_suhail_transactions.py", env={"SUHAIL_OUT": str(out)})
        new = pd.read_csv(out / "suhail_riyadh_tx_raw.csv", dtype=str)
        hist = pd.concat([hist, new[hist.columns.intersection(new.columns)]], ignore_index=True)
        hist = hist.drop_duplicates(subset=KEY, keep="last")
    hist = hist.sort_values("date")
    hist.to_csv(CANON, index=False, encoding="utf-8-sig")
    print(f"[fetch] history {n0:,} -> {len(hist):,} deals, {hist.date.min()} .. {hist.date.max()} -> {CANON.relative_to(ROOT)}")
    return hist


def quarter_ok(qid, today):
    y, q = divmod(int(qid), 10)
    return today >= dt.date(y, 3 * (q - 1) + 1, 1) + dt.timedelta(days=45)


def step_medians(hist, today):
    s = hist[hist.province_name == "الرياض"].copy()
    s["psqm"] = pd.to_numeric(s.psqm, errors="coerce")
    s["qid"] = s.date.str[:4].astype(int) * 10 + (s.date.str[5:7].astype(int) - 1) // 3 + 1
    s["t"] = s.property_type.map(TYPE_MAP)
    s = s[s.t.notna() & s.psqm.between(500, 50_000) & (s.qid >= FIRST_SUHAIL_Q)]
    s = s[s.qid.map(lambda q: quarter_ok(q, today))]
    g = s.groupby(["district_ar", "qid", "t"]).psqm.agg(["median", "size"]).reset_index()
    g = g[g["size"] >= 3]
    train_d = set(pd.read_csv(ROOT / "data/processed/features_riyadh_v2.csv", encoding="utf-8-sig", usecols=["district_ar"]).district_ar)
    g = g[g.district_ar.isin(train_d)]
    new = pd.DataFrame({"district_ar": g.district_ar, "quarter_id": g.qid,
                        **{f: (g.t == t).astype(int) for t, f in FLAGS.items()},
                        "deed_counts": g["size"], "y_true_psqm": g["median"]})
    old = pd.read_csv(MEDIANS, encoding="utf-8-sig")
    keep = old[old.quarter_id < FIRST_SUHAIL_Q]
    out = pd.concat([keep, new[old.columns]], ignore_index=True)
    cols = ["district_ar", "quarter_id"] + list(FLAGS.values())
    same = (len(out) == len(old) and old.sort_values(cols).reset_index(drop=True).round(6)
            .equals(out.sort_values(cols).reset_index(drop=True).round(6)))
    if not same:
        out.to_csv(MEDIANS, index=False, encoding="utf-8-sig")
    per_q = out.groupby("quarter_id").size().to_dict()
    print(f"[medians] {len(old)} -> {len(out)} rows{' (unchanged, file left as is)' if same else ''}; "
          f"rows per quarter {per_q}; latest {out.quarter_id.max()}")
    return int(out.quarter_id.max())


def monitor_now():
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    bench = json.loads((ROOT / "data/processed/monitor_benchmark.json").read_text(encoding="utf-8"))
    code = ("import json,sys; sys.path.insert(0,'scripts/monitoring'); from fastapi.testclient import TestClient; import api.main as M;"
            "from accuracy_monitor import evaluate; b=json.load(open('data/processed/monitor_benchmark.json',encoding='utf-8'));"
            "c=TestClient(M.app); c.__enter__(); print('RESULT'+json.dumps(evaluate(lambda p,x: c.post(p,json=x).json(), b)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return json.loads(out.split("RESULT", 1)[1].strip().splitlines()[0]), bench["baseline"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true", help="reuse the canonical history (no scrape)")
    ap.add_argument("--no-tests", action="store_true")
    a = ap.parse_args()
    today = dt.date.today()
    before, base = monitor_now()
    hist = step_fetch(a.skip_fetch)
    latest = step_medians(hist, today)
    run("scripts/serving_fits/refresh_riyadh_serving_lags.py")
    run("scripts/data_riyadh/build_riyadh_deals.py")
    run("scripts/data_riyadh/build_riyadh_market_json.py")
    run("scripts/data_riyadh/aggregate_suhail_quarterly.py", env={"SUHAIL_TX": str(CANON)})
    split = (pd.Timestamp(today) - pd.DateOffset(months=6)).date().isoformat()
    run("scripts/serving_fits/fit_conformal_riyadh.py", "--split", split)
    run("scripts/serving_fits/score_riyadh_deals_pit.py")                  # honest scores for the learning reports
    run("scripts/monitoring/backtest.py")
    subprocess.run([sys.executable, "scripts/monitoring/drift_report.py"], cwd=ROOT)   # exit 1 = drift alert: read it
    if not a.no_tests:
        subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=ROOT, check=True)
    after, _ = monitor_now()
    print("\n[monitor] Riyadh  baseline {b}  before {x}  after {y}".format(
        b=base["riyadh"], x=before["riyadh"], y=after["riyadh"]))
    if after["riyadh"]["medape_pct"] > before["riyadh"]["medape_pct"] + 3 or after["riyadh"]["failed"]:
        print("!! Riyadh benchmark got worse by > 3 pp after the refresh: inspect before deploying. Baseline NOT updated.")
        sys.exit(1)
    run("scripts/monitoring/build_monitor_benchmark.py", "--rebaseline")
    y, q = divmod(latest, 10)
    print(f"""
Refresh done: Riyadh lags now {y} Q{q}. Deploy checklist (not done automatically):
  1. hub:  HfApi().create_commit(repo_id="Turki-Almurahhem/thaman-models", operations=[
             CommitOperationAdd("models/riyadh_meta.json", "models/riyadh_meta.json")], ...)
     then set HUB_REVISION in download_models.py to the new hub commit sha (the image bakes that revision)
  2. git add data/processed/riyadh_district_type_quarter_medians.csv data/processed/conformal_riyadh.json \\
             data/processed/riyadh_deals_serving_preds.csv data/processed/riyadh_deals_pit_preds_raw.csv \\
             data/processed/riyadh_market.json \\
             data/raw/suhail_riyadh_quarterly.csv data/processed/monitor_benchmark.json && git commit
  3. push HF + origin; check /health data_freshness.riyadh_district_type_lags shows {y} Q{q}""")


if __name__ == "__main__":
    main()
