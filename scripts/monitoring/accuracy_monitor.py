"""
accuracy_monitor.py
===================
Weekly live accuracy + data-freshness check (run by the cloud health routine).

  python scripts/monitoring/accuracy_monitor.py [--base https://turki-almurahhem-thaman.hf.space]

1. Scores the fixed benchmark (data/processed/monitor_benchmark.json: real sales the models never
   trained on; Riyadh cases only from the local monitor_benchmark_riyadh.json) against the API and compares MedAPE / bias / range coverage with the stored baseline.
2. Reads /health data_freshness: how many quarters old the price lookups are.
Prints one JSON report; exit code 1 on any alert. Alerts:
  MedAPE > 1.15 × baseline or +3 pp · |bias| > 10% · range coverage < 70% · lookups > 2 quarters stale
  · any request failing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data/processed/monitor_benchmark.json"
# Riyadh cases are individual Suhail deals (price + location). Suhail's terms forbid redistributing its
# data, so they live in a local, gitignored file; without it the Riyadh benchmark is skipped.
BENCH_RIYADH = ROOT / "data/processed/monitor_benchmark_riyadh.json"
CITY = {"nyc": ("/predict", "predicted_price", "confidence_low", "confidence_high"),
        "riyadh": ("/predict/riyadh", "predicted_price_sqm", "confidence_low_sqm", "confidence_high_sqm"),
        # co-op/condo apartments: must come from same-building comparables (a model price = broken path).
        # These sales are also in the comparables history, so read the number as a break detector.
        "nyc_units": ("/predict", "predicted_price", "confidence_low", "confidence_high")}
EXPECT_METHOD = {"nyc_units": "building_comparables"}


def load_benchmark():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    if BENCH_RIYADH.exists():
        bench["riyadh"] = json.loads(BENCH_RIYADH.read_text(encoding="utf-8"))["riyadh"]
    return bench


def evaluate(post, bench):
    out = {}
    for city, (path, kp, klo, khi) in CITY.items():
        if not bench.get(city):
            continue
        pred, true, cov, fail = [], [], [], 0
        for case in bench[city]:
            try:
                r = post(path, case["body"])
                p, lo, hi = float(r[kp]), float(r[klo]), float(r[khi])
                if city in EXPECT_METHOD and r.get("valuation_method") != EXPECT_METHOD[city]:
                    raise ValueError("wrong valuation path")
            except Exception:
                fail += 1
                continue
            pred.append(p); true.append(case["true"]); cov.append(lo <= case["true"] <= hi)
        pred, true = np.array(pred), np.array(true)
        out[city] = {"n": int(len(pred)), "failed": fail,
                     "medape_pct": round(float(np.median(np.abs(pred / true - 1)) * 100), 2),
                     "bias_pct": round(float(np.expm1(np.median(np.log(pred / true))) * 100), 1),
                     "coverage_pct": round(float(np.mean(cov) * 100), 1)}
    return out


def alerts(cur, base, fresh):
    a = []
    for city, m in cur.items():
        b = base.get(city, {})
        if m["failed"]:
            a.append(f"{city}: {m['failed']} requests failed")
        if b and m["medape_pct"] > max(b["medape_pct"] * 1.15, b["medape_pct"] + 3):
            a.append(f"{city}: MedAPE {m['medape_pct']}% vs baseline {b['medape_pct']}%")
        if abs(m["bias_pct"]) > 10:
            a.append(f"{city}: bias {m['bias_pct']:+}%")
        if m["coverage_pct"] < 70:
            a.append(f"{city}: range coverage {m['coverage_pct']}% (target 80%)")
    for k, v in (fresh or {}).items():
        if isinstance(v, dict) and v.get("alert_if_stale", True) and v.get("quarters_stale", 0) > 2:
            a.append(f"{k}: price lookups {v['quarters_stale']} quarters stale (latest {v.get('latest')})")
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="https://turki-almurahhem-thaman.hf.space")
    a = ap.parse_args()
    import requests
    s = requests.Session()
    bench = load_benchmark()
    cur = evaluate(lambda path, body: s.post(a.base + path, json=body, timeout=120).json(), bench)
    fresh = s.get(a.base + "/health", timeout=60).json().get("data_freshness", {})
    al = alerts(cur, bench["baseline"], fresh)
    print(json.dumps({"current": cur, "baseline": bench["baseline"], "freshness": fresh, "alerts": al,
                      "status": "ALERT" if al else "OK"}, ensure_ascii=False, indent=2))
    sys.exit(1 if al else 0)


if __name__ == "__main__":
    main()
