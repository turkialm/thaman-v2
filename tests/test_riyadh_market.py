"""Riyadh market context: /riyadh/district-trend, /riyadh/market-index (display data, not model inputs)."""
import sys
from pathlib import Path

import pytest

from api.riyadh_market import norm_district

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "data_riyadh"))
from build_riyadh_deals import norm  # noqa: E402


@pytest.mark.parametrize("name", ["حي الورود", "الورود", "إشبيلية", "اشبيليه", "الملقا", "  حي  النخيل ", "الرَّحمانية", "ـالعليا"])
def test_api_norm_matches_build_script(name):
    # Keys in riyadh_market.json are made by the build script's norm(); the API must normalise identically.
    assert norm_district(name) == norm(name)


def test_district_trend_known_district(client):
    r = client.get("/riyadh/district-trend", params={"district": "حي الورود"})
    assert r.status_code == 200 and "max-age" in r.headers.get("cache-control", "")
    d = r.json()
    assert d["available"] is True and d["district"] == "الورود"
    assert len(d["years"]) == len(d["median_psqm"]) == len(d["deals"]) >= 3
    assert d["years"] == sorted(d["years"]) and min(d["deals"]) >= d["min_deals_per_year"]
    assert all(500 <= v <= 50_000 for v in d["median_psqm"])
    assert d["source"].startswith("MOJ")


def test_district_trend_unknown_district_is_not_an_error(client):
    r = client.get("/riyadh/district-trend", params={"district": "لا يوجد"})
    assert r.status_code == 200 and r.json()["available"] is False


def test_district_trend_requires_district(client):
    assert client.get("/riyadh/district-trend").status_code == 422


def test_market_index_series_align(client):
    d = client.get("/riyadh/market-index").json()
    n = len(d["quarters"])
    assert n >= 20 and d["quarters"][0] == "2021 Q1"
    assert all(len(v) == n for v in d["series"].values())
    idx = [v for v in d["series"]["riyadh_index"] if v is not None]
    assert 95 < sum(idx[8:12]) / 4 < 105        # 2023 Q1–Q4 average ≈ 100 (base year)


def test_riyadh_meta_wires_trend_and_growth_overlay(client):
    m = client.get("/api/riyadh/meta").json()
    assert m["market"]["district_trend"] == "/riyadh/district-trend"
    assert "growth_5y" in {o["id"] for o in m["overlays"]}
