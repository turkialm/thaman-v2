"""
daily_check.py: a daily health check of the LIVE Space, run from the Mac (the cloud routine cannot reach the
Space). Standard library only, so the system python3 runs it.

Checks (each ✅ / ❌ in a short Arabic report):
  1. /health: status ok, models loaded, integrity ok; data freshness (an alerting lookup > 2 quarters stale fails,
     as accuracy_monitor.py).
  2. /metrics: answers, with the headline figures of the three cities.
  3. Fixed prices: a few pinned properties per city (Riyadh, Jeddah, NYC) through the same endpoints the UI calls;
     a price more than TOL away from its pin fails (an intended model change means updating PINS in the same commit).
  4. Speed: each priced request under SLOW_S seconds (ledger rule 2: time user-facing steps on the live Space).

Writes reports/daily_checks/YYYY-MM-DD.md (gitignored) and prints the report. Exit code 0 when everything passes,
1 when anything fails. --notify also shows a macOS notification on failure (osascript; no settings change).

  python3 scripts/monitoring/daily_check.py [--base URL] [--notify]

Requests: 1 + 1 + 9 = 11, about one per second, far below the Space's rate limit.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://turki-almurahhem-thaman.hf.space"
OUT = ROOT / "reports" / "daily_checks"
TOL = 0.05            # ±5% from the pin
SLOW_S = 10.0         # seconds per priced request (the Space can wake from sleep: the first call is retried once)

# Pinned prices, live Space 2026-12-23 (after the security-fixes deploy, GitHub 2bd4025 / Space 3f1e155).
RIY = {"latitude": 24.7136, "longitude": 46.6753}
JED = {"latitude": 21.58, "longitude": 39.17}
PINS = [
    ("الرياض", "شقة 150 م²", "/api/riyadh/predict?explain=false", {**RIY, "property_type": "apartment", "values": {"area": 150}}, 1_303_950),
    ("الرياض", "أرض 600 م²", "/api/riyadh/predict?explain=false", {**RIY, "property_type": "residential_plot", "values": {"area": 600}}, 3_804_600),
    ("الرياض", "فيلا 400 م²", "/api/riyadh/predict?explain=false", {**RIY, "property_type": "villa", "values": {"area": 400}}, 3_629_200),
    ("جدة", "شقة 180 م²", "/api/jeddah/predict?explain=false", {**JED, "property_type": "apartment", "values": {"area": 180}}, 717_690),
    ("جدة", "أرض 600 م²", "/api/jeddah/predict?explain=false", {**JED, "property_type": "residential_plot", "values": {"area": 600}}, 2_844_137),
    ("نيويورك", "بيت A1 2,000 قدم²", "/predict?explain=false",
     {"latitude": 40.6872, "longitude": -73.9418, "gross_square_feet": 2000, "building_age": 100, "bldgclass": "A1",
      "borough": 3, "numfloors": 2, "residential_units": 1}, 1_800_313),
    ("نيويورك", "شقة تعاونية D4 900 قدم²", "/predict?explain=false",
     {"latitude": 40.7831, "longitude": -73.9712, "gross_square_feet": 900, "building_age": 60, "bldgclass": "D4",
      "borough": 1, "numfloors": 15, "residential_units": 100}, 549_844),
]
# Must be refused (L-49): NaN area -> 422 in each city.
REFUSE = [("الرياض", "/api/riyadh/predict?explain=false", {**RIY, "property_type": "apartment", "values": {"area": "nan"}}),
          ("جدة", "/api/jeddah/predict?explain=false", {**JED, "property_type": "apartment", "values": {"area": "nan"}})]


def call(base, path, body=None, timeout=60):
    """(status, json or None, seconds)."""
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "thaman-daily-check"},
                                 method="GET" if body is None else "POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null"), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        return e.code, None, time.monotonic() - t0
    except Exception:
        return None, None, time.monotonic() - t0


def price_of(j):
    return (j or {}).get("prediction") or (j or {}).get("predicted_price")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--notify", action="store_true")
    a = ap.parse_args()
    lines, fails = [], []

    def ok(cond, text):
        lines.append(f"{'✅' if cond else '❌'} {text}")
        if not cond:
            fails.append(text)

    st, h, sec = call(a.base, "/health", timeout=120)          # wakes a sleeping Space
    if st is None:
        time.sleep(30)
        st, h, sec = call(a.base, "/health", timeout=120)
    good = st == 200 and h and h.get("status") == "ok" and h.get("model_loaded") and h.get("jeddah_loaded") \
        and (h.get("integrity") or {}).get("ok")
    ok(bool(good), f"الصحة (/health): {'سليم' if good else f'رمز {st}'}")
    for k, v in ((h or {}).get("data_freshness") or {}).items():
        if isinstance(v, dict) and v.get("alert_if_stale"):
            stale = v.get("quarters_stale", 0)
            ok(stale <= 2, f"حداثة البيانات {k}: آخر ربع {v.get('latest')}، متأخرة {stale} أرباع")

    st, m, sec = call(a.base, "/metrics")
    if st == 200 and m:
        r, j = m.get("riyadh") or {}, m.get("jeddah") or {}
        nb = next((x for x in (m.get("live_accuracy") or {}).get("rows", []) if x.get("id") == "nyc_buildings"), {})
        ok(r.get("deed_medape") and j.get("deed_medape"),
           f"المقاييس (/metrics): الرياض {r.get('deed_medape')}%، جدة {j.get('deed_medape')}%، نيويورك {nb.get('after')}%")
    else:
        ok(False, f"المقاييس (/metrics): رمز {st}")

    for city, label, path, body, pin in PINS:
        st, j, sec = call(a.base, path, body)
        p = price_of(j)
        if st == 200 and p:
            dev = p / pin - 1
            ok(abs(dev) <= TOL, f"{city}، {label}: {p:,.0f} (المثبت {pin:,.0f}، فرق {dev * 100:+.1f}%)")
            ok(sec <= SLOW_S, f"{city}، {label}: الزمن {sec:.1f} ث")
        else:
            ok(False, f"{city}، {label}: رمز {st}")
        time.sleep(1)
    for city, path, body in REFUSE:
        st, _, _ = call(a.base, path, body)
        ok(st == 422, f"{city}: قيمة غير رقمية تُرفض (422): رمز {st}")
        time.sleep(1)

    head = f"فحص ثمن اليومي {datetime.now():%Y-%m-%d %H:%M}: " + ("✅ كل شي سليم" if not fails else f"❌ {len(fails)} مشكلة")
    report = "\n".join([head, "", *lines]) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{date.today()}.md").write_text(report, encoding="utf-8")
    print(report)
    if fails and a.notify:
        msg = f"{len(fails)} مشكلة: {fails[0][:80]}".replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "ثمن: فشل الفحص اليومي"'], check=False)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
