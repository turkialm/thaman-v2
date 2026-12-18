"""scripts/monitoring/accuracy_monitor.py: alert rules + benchmark sanity."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
from accuracy_monitor import alerts, evaluate  # noqa: E402

BASE = {"nyc": {"medape_pct": 19.0, "bias_pct": 0.0, "coverage_pct": 80.0}}


def _m(**kw):
    return {"nyc": {"n": 150, "failed": 0, "medape_pct": 19.0, "bias_pct": 0.0, "coverage_pct": 80.0, **kw}}


def test_quiet_when_on_baseline():
    assert alerts(_m(), BASE, {}) == []


def test_alerts_fire():
    assert any("MedAPE" in a for a in alerts(_m(medape_pct=23.1), BASE, {}))   # the pre-fix live NYC value
    assert any("bias" in a for a in alerts(_m(bias_pct=-11.8), BASE, {}))
    assert any("coverage" in a for a in alerts(_m(coverage_pct=60), BASE, {}))
    assert any("failed" in a for a in alerts(_m(failed=2), BASE, {}))


def test_freshness_policy():
    stale = {"riyadh_district_type_lags": {"quarters_stale": 3, "alert_if_stale": True},
             "nyc_nta_lags": {"quarters_stale": 6, "alert_if_stale": False}}
    a = alerts(_m(), BASE, stale)
    assert len(a) == 1 and "riyadh" in a[0]


def test_benchmark_matches_local_api(client):
    from accuracy_monitor import load_benchmark
    bench = load_benchmark()   # Riyadh cases: MOJ open-data deeds of 2026 Q2 (v17)
    small = {"nyc": bench["nyc"][:10], "riyadh": bench["riyadh"][:10], "nyc_units": bench["nyc_units"][::15]}
    cur = evaluate(lambda p, b: client.post(p, json=b).json(), small)
    # nyc_units fail unless priced by building comparables (catches a broken apartment path)
    assert cur["nyc"]["failed"] == 0 and cur["nyc_units"]["failed"] == 0
    assert len(bench["riyadh"]) == 150 and cur["riyadh"]["failed"] == 0


def test_health_reports_freshness(client):
    f = client.get("/health").json()["data_freshness"]
    assert f["riyadh_district_type_lags"]["quarters_stale"] <= 2
    # NYC frozen 2026-12-16: its sales layer is reported but must never raise a staleness alert
    assert f["nyc_sales"]["alert_if_stale"] is False
