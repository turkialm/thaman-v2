"""Conformal intervals (models/conformal.py): quantile rule, coverage guarantee, API wiring."""
import json
import math

import numpy as np
import pytest

from models.conformal import ConformalIntervals, fit_mondrian, weighted_quantile

ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent


def test_unweighted_quantile_is_order_statistic():
    s = np.arange(1, 10, dtype=float)                        # n = 9
    assert weighted_quantile(s, 0.2) == 8.0                  # ceil(10 * 0.8) = 8th smallest
    assert weighted_quantile(s, 0.05) == math.inf            # ceil(10 * 0.95) = 10 > n


def test_uniform_weights_match_unweighted():
    s = np.random.default_rng(0).exponential(size=200)
    assert weighted_quantile(s, 0.1, np.ones(200)) == weighted_quantile(s, 0.1)


def test_split_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(1)
    hits = []
    for _ in range(300):                                     # P(cover) >= 1 - alpha, averaged over draws
        s = np.abs(rng.standard_t(3, size=201))
        hits.append(s[200] <= weighted_quantile(s[:200], 0.2))
    assert 0.76 <= np.mean(hits) <= 0.86


def test_mondrian_falls_back_for_small_groups():
    t = fit_mondrian(np.r_[np.full(50, 0.1), np.full(5, 3.0)], ["a|x"] * 50 + ["b|x"] * 5,
                     alpha=0.2, min_n=30, fallback=lambda g: g.split("|")[0])
    assert "a|x" in t and "b|x" not in t


@pytest.mark.parametrize("city", ["nyc", "riyadh"])
def test_fitted_tables_meet_target_out_of_time(city):
    d = json.loads((ROOT / f"data/processed/conformal_{city}.json").read_text())
    chk = d["temporal_check"]["mondrian_" + ("borough_tier" if city == "nyc" else "type_dispersion") + "_recency"]
    assert chk["coverage"] >= d["level"] - 0.03              # held-out later period, not the fit data
    ci = ConformalIntervals(ROOT / f"data/processed/conformal_{city}.json")
    lo, hi = ci.interval(100.0, "no-such-group")             # unknown group → global quantile
    assert lo < 100 < hi and lo * hi == pytest.approx(100.0 ** 2)


def test_api_ranges_are_calibrated(client):
    nyc = client.post("/predict", json={"latitude": 40.6892, "longitude": -73.9442, "gross_square_feet": 1800,
                                        "building_age": 55, "bldgclass": "A1", "borough": 3, "numfloors": 2,
                                        "residential_units": 1}).json()
    ryd = client.post("/predict/riyadh", json={"latitude": 24.7136, "longitude": 46.6753,
                                               "property_type": "apartment", "area_sqm": 150}).json()
    for r, p, lo, hi in ((nyc, "predicted_price", "confidence_low", "confidence_high"),
                         (ryd, "predicted_total_sar", "confidence_low_sar", "confidence_high_sar")):
        assert r["interval_level"] == 0.8
        assert r[lo] < r[p] < r[hi]
        assert r[lo] * r[hi] == pytest.approx(r[p] ** 2, rel=0.01)   # symmetric in log space
