"""One guard per docs/LEARNING_LEDGER.md entry: each test blocks a mistake that already happened once."""
import ast
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _serving_sources():
    return sorted([*ROOT.glob("api/*.py"), *ROOT.glob("models/*.py")])


def test_L1_no_catch_warnings_on_the_request_path():
    """warnings.catch_warnings is process-global, not thread-safe: under concurrent requests it leaked
    sklearn's feature-name warning (and can drop unrelated filters). Serving code must avoid it."""
    bad = []
    for p in _serving_sources():
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "catch_warnings":
                bad.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert not bad, f"catch_warnings in serving code: {bad}"


@pytest.mark.parametrize("layer,limit", [("nta", 500_000), ("district", 260_000)])
def test_L2_L9_map_layers_are_compact(client, layer, limit):
    """The NTA layer once shipped 15-decimal coordinates (644 KB, the page's slowest request); the
    district layer bypassed the compactor by returning its source file as is (L-9)."""
    r = client.get(f"/layers/{layer}")
    if r.status_code == 503:
        pytest.skip(f"{layer} layer not built here")
    assert len(r.content) < limit, len(r.content)
    assert b"\\u06" not in r.content            # Arabic as UTF-8, not \\u escapes
    geoms = json.dumps([f["geometry"] for f in r.json()["features"][:20]])
    decimals = max(len(m) for m in re.findall(r"-?\d+\.(\d+)", geoms))
    assert decimals <= 5, decimals


def test_L3_pending_explanation_placeholder_is_never_animated():
    """chart.animate() on the price-first placeholder div threw and blanked the result."""
    src = (ROOT / "frontend/app/results.js").read_text(encoding="utf-8")
    for line in src.splitlines():
        if "chart.animate()" in line and "replaceWith" not in line:
            assert 'contains("th-shap-pending")' in line, line


@pytest.mark.skipif(not shutil.which("ruff") and not shutil.which("uvx"), reason="ruff not installed")
def test_L4_ruff_clean_over_the_whole_repo():
    """Lint once ran only on chosen folders and missed findings elsewhere; it covers '.' now."""
    cmd = ["ruff", "check", ".", "-q"] if shutil.which("ruff") else ["uvx", "ruff", "check", ".", "-q"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:]


def test_L5_slim_image_installs_openmp():
    """python:*-slim has no libgomp; LightGBM/XGBoost failed to import until libgomp1 was added."""
    df = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    if "slim" in df.split("\n", 1)[0]:
        assert "libgomp1" in df


def test_L6_served_metrics_match_the_loaded_models(client):
    """Docs and prompts drifted from the deployed models (Riyadh v11 vs v14, dead-learner weights).
    /metrics is the single source; it must name the versions the scorer actually loaded."""
    m = client.get("/metrics").json()
    riyadh_meta = json.loads((ROOT / "models/riyadh_meta.json").read_text(encoding="utf-8"))
    assert m["riyadh"]["version"] == riyadh_meta["model_version"]
    assert m["riyadh"]["n_features"] == len(riyadh_meta["feature_names"])
    assert m["nyc"]["version"] == "v22"  # NYC is frozen


def test_L7_fast_catboost_shap_equals_catboost_and_skips_background():
    """The fast CatBoost TreeSHAP must equal CatBoost's own ShapValues, and background prefetches must
    keep CatBoost's GIL-free path (the fast one holds the GIL: price-only p50 went 4 -> 63 ms)."""
    import catboost as cb
    import joblib
    import numpy as np

    from models import stack_shap as SS

    for path in ("models/thaman_stack.pkl", "models/riyadh_stack.pkl"):
        m = joblib.load(ROOT / path)["cat"]
        fn = SS._catboost_treeshap(m)
        assert fn is not None, path
        X = (np.random.default_rng(3).normal(size=(6, len(m.feature_names_))) * 3).astype(np.float32)
        X[0, ::5] = np.nan
        ref = np.asarray(m.get_feature_importance(cb.Pool(X), type="ShapValues"))
        assert np.abs(fn(X) - ref).max() < 1e-6
        assert np.abs(SS.tree_contributions(m, X, fast=False) - ref).max() == 0
    src = (ROOT / "models/stack_shap.py").read_text(encoding="utf-8")
    assert "_BG.submit(self._compute, key, x, False)" in src


def test_L8_baked_hub_revision_is_current():
    """Hub files are baked into the image at HUB_REVISION: a hub upload without moving the pin would
    leave the live Space on old models/data. Skipped offline."""
    import download_models as D

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        head = api.model_info(D.REPO_ID).sha
        have = set(api.list_repo_files(D.REPO_ID, revision=D.HUB_REVISION))
    except Exception as e:  # offline
        pytest.skip(f"hub unreachable: {e}")
    assert D.HUB_REVISION == head, f"set HUB_REVISION = {head!r} in download_models.py"
    assert not [f for f in D.FILES if f not in have]
    assert "RUN python download_models.py" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_L10_riyadh_explains_inline_even_when_price_first(client):
    """Riyadh's whole explanation costs ~2 ms, so it stays inline: honouring explain=false would make
    the UI pay a second ~500 ms round trip. The UI skips the second call when explained is true."""
    r = client.post("/api/riyadh/predict?explain=false", json={
        "latitude": 24.7136, "longitude": 46.6753, "property_type": "apartment", "values": {"area": 120}})
    assert r.status_code == 200
    j = r.json()
    assert j["explained"] is True and len(j["shap"]) > 0


def test_L11_riyadh_training_is_order_deterministic():
    """Riyadh retrains gave MedAPE 15.8–16.7% on identical rows/settings: the polars group_by row order
    and a district template picked by an unstable sort on quarter_id alone. Both are pinned now."""
    src = (ROOT / "training/train_riyadh_stack.py").read_text(encoding="utf-8")
    assert 'sort_values("quarter_id").groupby' not in src
    assert src.count("_district_template(df)") >= 1     # v17: the Suhail extension (the other caller) is gone
    split = src.index('work_mask = df["quarter_id"] < cutoff_qid')
    assert 'df = df.sort_values(["quarter_id", "district_ar"' in src[split - 600:split]
    assert "random_state=42" not in src and "random_seed=42" not in src   # SEED env, default 42


def test_L12_fill_median_has_no_holdout_leak_flag():
    """The type-lag fill median used every row, holdout included; the leak-free path must exist."""
    src = (ROOT / "training/train_riyadh_stack.py").read_text(encoding="utf-8")
    assert 'df.loc[df["quarter_id"] < _CUT, TARGET].median()' in src


def test_L13_scoreboard_iaao_formulas():
    """PRD/COD are easy to get subtly wrong; they decided the de-regression rejection (L-13)."""
    import importlib.util

    import numpy as np
    spec = importlib.util.spec_from_file_location("sb", ROOT / "scripts/monitoring/scoreboard.py")
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)
    y = np.array([100.0, 200.0, 400.0])
    m = sb.metrics(y, y * np.array([1.2, 1.0, 0.8]))
    assert m["median_ratio"] == 1.0
    assert m["cod"] == round(100 * np.mean([0.2, 0.0, 0.2]), 1)
    assert m["prd"] == round(1.0 / ((120 + 200 + 320) / 700), 3)     # mean ratio / weighted mean ratio
    assert m["medape"] == 20.0


def test_L15_nyc_estimate_needs_only_location_type_area(client):
    """Phase 3: age, floors and units are optional (defaults validated out of time: 16.58% -> 16.77% MedAPE).
    The minimal request must work and equal an explicit request with the same defaults."""
    base = {"latitude": 40.6892, "longitude": -73.9442, "property_type": "A1", "region": "3"}
    r = client.post("/api/nyc/predict", json={**base, "values": {"area": 1800}})
    assert r.status_code == 200, r.text[:300]
    full = client.post("/api/nyc/predict", json={**base, "values": {"area": 1800, "age": 93, "floors": 2, "units": 1}})
    assert r.json()["prediction"] == full.json()["prediction"]
    meta = client.get("/api/nyc/meta").json()
    assert [f["id"] for f in meta["fields"] if f.get("required")] == ["area"]


def test_L16_main_page_has_one_blocking_stylesheet_and_no_cdn(client):
    """Phase 3: 13 render-blocking stylesheets (one on a CDN) became one bundle; Leaflet is self-hosted.
    The bundle must keep every sheet, absolute font urls, and Leaflet must stay the published file."""
    import base64
    import hashlib

    html = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    assert re.findall(r'<link rel="stylesheet" href="([^"]+)"', html) == ["/ui/app.bundle.css"]
    assert "unpkg.com" not in html
    css = client.get("/ui/app.bundle.css").text
    from api.main import _CSS_BUNDLE
    for rel in _CSS_BUNDLE:
        assert (ROOT / "frontend" / rel).exists() and f"/* {rel} */" in css
    assert "@import" not in css and "url(plex-" not in css and "url(/ui/shared/fonts/plex-sans-latin-400.woff2)" in css
    js = (ROOT / "frontend/vendor/leaflet/leaflet-1.9.4.js").read_bytes()
    assert base64.b64encode(hashlib.sha256(js).digest()).decode() == "20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo="


def test_L17_L18_no_load_shift_and_touch_pills_grow():
    """L-17: the empty form card and the late two-row mobile top bar shifted the page on every load
    (CLS 0.117). L-18: forcing 44 px buttons inside fixed-height pills made them overflow."""
    app = (ROOT / "frontend/app/app.css").read_text(encoding="utf-8")
    layout = (ROOT / "frontend/shared/components/layout.css").read_text(encoding="utf-8")
    controls = (ROOT / "frontend/shared/components/controls.css").read_text(encoding="utf-8")
    assert "#form:empty { display: none; }" in app
    assert ".th-main { grid-row: 2; }" in layout and "minmax(100px, auto) 1fr" in layout
    assert "minmax(114px, auto) 1fr" in controls
    assert "html :is(.th-lang, .th-segmented) { block-size: auto; }" in controls
    main = (ROOT / "frontend/app/main.js").read_text(encoding="utf-8")
    assert 'replace($("#intro"), emptyState(3))' in main


def test_L19_riyadh_learning_reports_use_point_in_time_scores():
    """L-19: deal scores from today's API used lag maps newer than the deals (look-ahead). Reports read
    the point-in-time file, whose lag map for each quarter ends before it."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    import refresh_riyadh_serving_lags as L
    from score_riyadh_deals_pit import prev_quarter
    assert [prev_quarter(q) for q in (20261, 20262, 20264)] == [20254, 20261, 20263]
    lm, _, last = L.build(asof=20262)
    assert last <= 20262 and all(v["quarter"] <= 20262 for v in lm.values())
    for f in ("backtest.py", "scoreboard.py", "drift_report.py"):
        src = (ROOT / "scripts/monitoring" / f).read_text(encoding="utf-8")
        assert "riyadh_deals_serving_preds" not in src, f
    # v17: the point-in-time file holds MOJ open deeds (tracked); every quarter's lags end before it
    import backtest as B
    import pandas as pd
    import score_riyadh_deals_pit as PIT
    assert B.RIYADH_PIT == PIT.OUT and PIT.OUT.name == "riyadh_moj_pit_preds_raw.csv"
    d = pd.read_csv(PIT.OUT, encoding="utf-8-sig")
    assert d.q.min() >= 20253 and d.pred_psqm.notna().all()


def test_L20_walk_forward_is_strict_and_drift_alerts_on_error_not_mix():
    """L-20: the backtest must never fit on its test month; input-mix shifts alone never alert."""
    import sys

    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    import backtest as B
    import drift_report as D
    df = pd.DataFrame({"d": pd.date_range("2026-01-01", "2026-09-30", freq="D")})
    seen = []
    B.walk_forward(df, "d", list(pd.period_range("2026-03", "2026-09", freq="M")), "quarterly",
                   lambda h: seen.append(h.d.max()) or None, lambda t, _: t)
    B.walk_forward(df, "d", list(pd.period_range("2026-03", "2026-09", freq="M")), "monthly",
                   lambda h: seen.append(h.d.max()) or None, lambda t, _: t)
    assert seen and all(s.day == pd.Timestamp(s).days_in_month for s in seen)   # history ends on a month end
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "c_cat": ["a"] * 2000})
    cur = pd.DataFrame({"x": rng.normal(3, 1, 600), "c_cat": ["b"] * 600, "m": ["2026-07", "2026-08", "2026-09"] * 200})
    served = {m: {"n": 200, "median_ratio": 1.0, "medape": 15.0} for m in ("2026-07", "2026-08", "2026-09")}
    r = D.drift(ref, cur, "m", {"x": "x", "c": "c_cat"}, served)
    assert r["alerts"] == [] and all(v["psi"]["x"] > 1 for v in r["months"].values())
    served["2026-09"]["median_ratio"] = 1.2
    assert any("2026-09 bias" in a for a in D.drift(ref, cur, "m", {"x": "x"}, served)["alerts"])


def test_L21_click_shows_feedback_before_the_coverage_check():
    """L-21: live NYC clicks showed nothing for ~0.5 s (up to 2.5 s) while covers() awaited the area polygons."""
    main = (ROOT / "frontend/app/main.js").read_text(encoding="utf-8")
    body = main[main.index("async function setLocation"):]
    assert body.index("M.placeMarker(m, lat, lon, onDrag") < body.index("await M.covers(")
    intro = main[main.index("function renderIntro"):]
    assert intro.index('showLoading($("#results"))') < intro.index("await setLocation(")


def test_L22_background_explanations_never_slow_a_user_explanation():
    """L-22: prefetches counted as 'in flight' and shared the per-model pool, so after a burst of
    price-only requests a user's explanation took CatBoost's 183 ms path (p95 66 -> 212 ms)."""
    import models.stack_shap as SS
    src = (ROOT / "models/stack_shap.py").read_text(encoding="utf-8")
    assert SS._BG_POOL is not SS._POOL and "pool = _BG_POOL if background else _POOL" in src
    assert "if not background:\n            with _ACTIVE_LOCK:\n                _ACTIVE[0] += 1" in src


def test_L23_riyadh_ranges_count_bulk_sales_once_and_widen_plots():
    """L-23: bulk subdivision batches (identical deeds) made plot ranges too narrow (67% coverage)."""
    import json
    import sys

    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    from fit_conformal_riyadh import ALPHA_BY_TYPE, market_deals
    d = pd.DataFrame({"date": pd.to_datetime(["2025-12-26"] * 5 + ["2025-12-27"]), "district_ar": ["a"] * 6,
                      "ptype": ["residential_plot"] * 6, "psqm": [1000.0] * 5 + [1100.0], "pred_psqm": [1000.0] * 6})
    assert len(market_deals(d)) == 2
    # L-24's per-type levels (plots 85%, apartments 75%) were tuned on Suhail deals; v17 (MOJ deeds) starts at 80%
    assert ALPHA_BY_TYPE == {}
    doc = json.loads((ROOT / "data/processed/conformal_riyadh.json").read_text(encoding="utf-8"))
    assert doc["alpha_by_type"] == ALPHA_BY_TYPE
    for f in ("scoreboard.py", "backtest.py"):
        assert "fit_ranges(" in (ROOT / "scripts/monitoring" / f).read_text(encoding="utf-8"), f


def test_L25_riyadh_deal_sample_does_not_depend_on_row_order():
    """L-25: the refresh re-sorted the deal history with an unstable sort; tied dates changed order and the
    same seed drew other deals. v17 calibrates on every MOJ deed (no sample), so there is nothing to draw."""
    src = (ROOT / "scripts/serving_fits/fit_conformal_riyadh.py").read_text(encoding="utf-8")
    assert ".sample(" not in src and "draw_sample" not in src

def test_L26_nearest_comparables_break_ties_by_row_not_platform():
    """L-26: cKDTree.query breaks distance ties differently on arm64 (localhost) and x86 (the Space): the
    Manhattan D4 pin priced 367,141 locally and 399,313 live from the same table."""
    import numpy as np
    from scipy.spatial import cKDTree

    from api.main import _nearest_k_stable
    pts = np.array([[0.0, 0.0]] * 4 + [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [3.0, 3.0]])
    d, i = _nearest_k_stable(cKDTree(pts), [0.0, 0.0], 6)
    assert list(i) == [0, 1, 2, 3, 4, 5]          # all four ties at 1.0 exist; the lowest rows win
    d, i = _nearest_k_stable(cKDTree(pts[::-1].copy()), [0.0, 0.0], 6)
    assert list(i) == [5, 6, 7, 8, 1, 2]          # reversed rows: same rule, same answer on any CPU
    src = (ROOT / "api/main.py").read_text(encoding="utf-8")
    assert "_nearest_k_stable(nt[0]" in src


def test_L27_local_files_match_the_hub_and_building_ties_prefer_evidence():
    """L-27: localhost served an older-or-newer luxury model than the Space (hub copy differed), and a building
    filed under two address spellings was picked by cKDTree tie order: 101 of 300 NYC benchmark cases differed."""
    import hashlib

    import download_models as D
    man = json.loads((ROOT / "models/hub_manifest.json").read_text(encoding="utf-8"))
    assert man["hub_revision"] == D.HUB_REVISION, "run scripts/deploy/hub_manifest.py after a hub upload"
    assert set(man["files"]) == set(D.FILES)
    bad = []
    for p, want in man["files"].items():
        f = ROOT / p
        if not f.exists():
            continue
        if "sha256" in want:
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != want["sha256"]:
                bad.append(p)
        elif f.stat().st_size != want["size"]:
            bad.append(p)
    assert not bad, f"local differs from the hub at HUB_REVISION (localhost != Space): {bad}"
    src = (ROOT / "api/main.py").read_text(encoding="utf-8")
    assert "(d[j], -b[cand[j]][6], cand[j])" in src      # nearest building, then most sales, then lowest row


def test_L28_riyadh_label_ignores_price_tier_except_for_plots(client):
    """L-28: building price tiers straddled the label cut-off (±64% vs ±66%) with no error difference, so
    "medium" buildings had more error than "low" ones out of time. Only plots keep tier-level labels."""
    w = {}
    for name, lat, lon, t in [("b_mid", 24.70, 46.70, "building"), ("b_hi", 24.83, 46.66, "building"),
                              ("p_hi", 24.81, 46.64, "residential_plot"), ("p_lo", 24.55, 46.85, "residential_plot")]:
        r = client.post("/predict/riyadh", json={"latitude": lat, "longitude": lon, "area_sqm": 600, "property_type": t}).json()
        w[name] = r["confidence_width"]
    import api.main as M
    assert M._riyadh_interval(2000, "building")[4] == M._riyadh_interval(9000, "building")[4]  # one width per type, any tier
    for name in ("b_mid", "b_hi"):                      # served width = type width (x L-30/31 factor when warned)
        r = client.post("/predict/riyadh", json={"latitude": {"b_mid": 24.70, "b_hi": 24.83}[name],
                        "longitude": {"b_mid": 46.70, "b_hi": 46.66}[name], "area_sqm": 600, "property_type": "building"}).json()
        assert w[name] == round(M._riyadh_interval(r["predicted_price_sqm"], "building", stale=bool(r["valuation_warnings"]))[4], 4)
    for name, lat, lon in (("p_hi", 24.81, 46.64), ("p_lo", 24.55, 46.85)):   # plots: width of their group (L-46)
        r = client.post("/predict/riyadh", json={"latitude": lat, "longitude": lon, "area_sqm": 600,
                                                  "property_type": "residential_plot"}).json()
        assert w[name] == round(M._riyadh_interval(r["predicted_price_sqm"], "residential_plot",
                                                   stale=bool(r["valuation_warnings"]), district=r["district_ar"])[4], 4)
    # L-46: apartments and plots are grouped by district dispersion, not price tier: tier has no effect
    assert M._riyadh_interval(2000, "residential_plot")[4] == M._riyadh_interval(9000, "residential_plot")[4]
    js = (ROOT / "frontend/shared/ui/result.js").read_text(encoding="utf-8")
    assert "r.label_width ??" in js


def test_L30_stale_district_lags_warn_and_widen(client):
    """L-30: districts outside the Real Estate Registry keep district x type lags from <= 2025 Q3; those
    predictions must say so and carry the wider range fitted for frozen lags (prices unchanged)."""
    import api.main as M
    lag_map = M._scorer._riyadh_meta["district_type_lag_map"]
    latest = max(v.get("quarter") or 0 for v in lag_map.values())
    assert M._riyadh_lag_staleness({"quarter": latest}, lag_map) is None
    assert M._riyadh_lag_staleness({}, lag_map) is None                       # city fallback is current
    assert M._riyadh_lag_staleness({"lag1": 1.0}, lag_map) == "before 2025"   # v12-era cell
    assert M._riyadh_lag_staleness({"quarter": 20253}, lag_map) == "2025 Q3"
    fresh, stale = M._riyadh_interval(5000, "building"), M._riyadh_interval(5000, "building", stale=True)
    assert stale[1] / stale[0] > fresh[1] / fresh[0] and stale[4] > fresh[4]
    body = {"latitude": 24.7136, "longitude": 46.6753, "property_type": "villa", "values": {"area": 300}}
    if M._riyadh_lag_staleness(lag_map.get("الورود|villa", {}), lag_map):
        r = client.post("/api/riyadh/predict", json=body).json()
        assert "RIYADH_STALE_DISTRICT" in r["warnings"] and r["warning_vars"].get("q")


def test_L31_missing_district_type_price_warns_and_widens(client):
    """L-31: with no district x type lag the model gets the city-wide type price (point-in-time buildings
    32.9 vs 25.5% MedAPE, range coverage 69%); the response must say so and carry the wider range."""
    import api.main as M
    lag_map = M._scorer._riyadh_meta["district_type_lag_map"]
    body = {"latitude": 24.61, "longitude": 46.70, "property_type": "building", "area_sqm": 500}   # Al-Jaradiyah
    # (Al-Olaya buildings got a cell once the scraper reached all districts, L-33)
    r = client.post("/predict/riyadh", json=body).json()
    if f"{r['district_ar']}|bldg" in lag_map:
        pytest.skip("this district now has a building price; pick another fixture")
    assert r["valuation_warnings"] == ["RIYADH_NO_DISTRICT_TYPE"] and r["district_data_quarter"] is None
    width = r["confidence_high_sqm"] / r["confidence_low_sqm"]
    assert width > M._riyadh_interval(r["predicted_price_sqm"], "building")[1] / M._riyadh_interval(r["predicted_price_sqm"], "building")[0]


def test_L32_missing_plot_price_comes_from_district_type_ratios():
    """L-32: a district without a plot lag used the city-wide plot price (deals sold 87% above it); plots now
    use the district's other-type lags x the city median ratio. Apartments and buildings keep the city price."""
    import api.main as M
    assert M._RIYADH_RATIO_FILL_TYPES == {"plot"}
    lm = {f"d{i}|{t}": {"lag1": v, "std1": 100.0} for i in range(12) for t, v in (("plot", 4000.0), ("bldg", 5000.0))}
    lm["x|bldg"] = {"lag1": 10000.0, "lag2": 9000.0, "std1": 200.0}
    f = M._riyadh_type_ratio_fill("x", "plot", lm)
    assert f["lag1"] == 8000.0 and f["lag2"] == 7200.0          # 10,000 x 0.8 city plot/building ratio
    assert M._riyadh_type_ratio_fill("nowhere", "plot", lm) is None


def test_L34_riyal_sign_is_not_flipped():
    """L-34: the riyal outline is already in SVG (y-down) coordinates; a font-style y-flip drew it upside down.
    Right way up: the vertical strokes' slanted cuts are at the top (small y), the hook at the bottom."""
    import re
    js = (ROOT / "frontend/shared/ui/format.js").read_text(encoding="utf-8")
    assert "matrix(1 0 0 -1" not in js and "scale(1,-1)" not in js.replace(" ", "")
    d = re.search(r'const RIYAL_D = "([^"]+)"', js).group(1)
    ys = [float(y) for y in re.findall(r",(-?\d+(?:\.\d+)?)", d)]
    assert min(ys) < 100 and "C50,1167,425,1088" in d      # stroke tops near y=0, hook curve at the bottom


def test_L35_identity_proof_fixtures_carry_no_warnings(client):
    """L-35: L-30's stale warning made the Riyadh identity fixture's result card taller than NYC's, so the
    identity proof failed for 8 combinations; it was not run before deploy. Fixtures must stay unwarned."""
    import ast
    src = (ROOT / "scripts/ui_checks/identity_proof.py").read_text(encoding="utf-8")
    state = ast.literal_eval(src.split("STATE = ", 1)[1].split("}", 1)[0] + "}")
    q = dict(kv.split("=") for kv in state["riyadh"].split("&"))
    r = client.post("/predict/riyadh", json={"latitude": float(q["lat"]), "longitude": float(q["lon"]),
                                             "property_type": q["type"], "area_sqm": float(q["area"])}).json()
    assert r["valuation_warnings"] == []


def test_L36_batch_page_fits_a_phone():
    """L-36: on a 390 px screen the batch page scrolled sideways by 754 px: the column chips were adjacent
    inline elements with no break point, and the auto grid column grew to fit them."""
    html = (ROOT / "frontend/batch.html").read_text(encoding="utf-8")
    js = (ROOT / "frontend/app/batch.js").read_text(encoding="utf-8")
    assert "grid-template-columns: minmax(0, 1fr)" in html
    assert 'b.required.map(code)' not in js and "codes(b.required)" in js


def test_L37_unit_comps_merge_address_spellings():
    """L-37: buildings without a BIN were keyed by their raw address, so '100 WEST 57TH STREET' and '100 W 57 ST'
    were two buildings (1,674 split, 10,915 sales) and each held half the same-building evidence."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    import build_nyc_unit_comps as B
    same = ["100 WEST 57TH STREET, 4B", "100 W 57 ST", "100 W. 57th Street Apt 12C", "100 WEST 57 STREET #5"]
    assert len({B.norm_address(a) for a in same}) == 1
    assert B.norm_address("230 CENTRAL PARK SOUTH") == "230 CENTRAL PARK S"
    assert B.norm_address("12 ST MARKS PLACE") == "12 ST MARKS PL"          # 'ST' as Saint is kept
    assert B.norm_address("100 W 57 ST") != B.norm_address("101 W 57 ST")
    assert "norm_address" in (ROOT / "scripts/serving_fits/build_nyc_unit_comps.py").read_text().split("def load():", 1)[1]


def test_L38_unit_sales_without_bin_borrow_the_building_bin():
    """L-38: 2025+ sales carry no BIN (co-ops 0.1%), so each building was keyed by BIN before 2025 and by
    address after; 2025+ co-op sales never matched their own building's history (2025: 0% same-building)."""
    import sys
    import pandas as pd
    sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    import build_nyc_unit_comps as B
    d = pd.DataFrame({"borough": [1, 1, 1, 1, 1], "block": [10, 10, 10, 10, 20], "lot": [5, 5, 7, 7, 1],
                      "address": ["1 W 1ST STREET, 2A", "1 WEST 1 ST", "9 E 2ND ST", "5 OTHER RD", "3 X ST"],
                      "bin": [1001234.0, None, 1005555.0, None, None]})
    out = B.fill_bin(d)
    assert out.bin.iloc[1] == 1001234.0          # same block + normalised address
    assert out.bin.iloc[3] == 1005555.0          # same lot (co-op unit sale on the building's lot)
    assert pd.isna(out.bin.iloc[4])              # nothing known -> stays address-keyed
    s = (ROOT / "scripts/serving_fits/build_nyc_unit_comps.py").read_text().split("def load():", 1)[1]
    assert s.index("fill_bin(d)") < s.index('d["bkey"]')


def test_L39_condo_units_keyed_by_condominium_number():
    """L-39: condo unit lots have no BIN from 2025 on (27% of 2025+ condo sales), and fill_bin cannot borrow one
    (each unit is its own lot), so they were address-keyed apart from their building. The DOF roll's
    condo_number is the building key for condos."""
    src = (ROOT / "scripts/serving_fits/build_nyc_unit_comps.py").read_text()
    body = src.split("def load():", 1)[1]
    assert 'd.loc[m, "bkey"] = ("C"' in body and "condo_number" in body
    import json
    doc = json.loads((ROOT / "data/processed/nyc_unit_comps.json").read_text(encoding="utf-8"))
    assert sum(1 for b in doc["buildings"] if str(b[0]).startswith("C")) > 1000


def test_L42_rei_not_newer_than_lags_and_index_rollforward_rule(monkeypatch):
    """L-42: the REI feature must not be refreshed past the lag map (fresh REI + stale lags scored worse); the price is
    rolled forward by the GASTAT Riyadh index from the lag quarter to the latest quarter published before today."""
    import json
    import numpy as np
    meta = json.loads((ROOT / "models/riyadh_meta.json").read_text(encoding="utf-8"))
    assert max(meta["rei_clean"]["quarters"]) <= meta["serving_lags_asof_quarter"]
    import api.main as M

    class _S:
        _riyadh_meta = {"serving_lags_asof_quarter": 20262}
    monkeypatch.setattr(M, "_scorer", _S())
    monkeypatch.setitem(M._RIYADH_INDEX, "series", {20261: 90.0, 20262: 100.0, 20263: 110.0, 20264: 120.0})
    assert M._riyadh_index_log(20263) == 0.0                       # nothing newer than the lags published yet
    assert np.isclose(M._riyadh_index_log(20264), np.log(1.10))    # latest strictly before today's quarter
    assert np.isclose(M._riyadh_index_log(20271), np.log(1.20))
    doc = json.loads((ROOT / "data/processed/riyadh_index_rollforward.json").read_text(encoding="utf-8"))
    assert str(meta["serving_lags_asof_quarter"]) in doc["riyadh_region"]


def test_L43_riyadh_cv_reports_honest_oof():
    """L-43: Riyadh district target stats are computed on the whole work set, so GroupKFold OOF leaks each district's own
    price. The trainer keeps the in-fold (cvfix) report path, and the README must not quote the leaky OOF as accuracy."""
    src = (ROOT / "training/train_riyadh_stack.py").read_text(encoding="utf-8")
    assert '"cvfix" in EXP' in src and "_cv_unseen" in src and '"cv_honest"' in src
    for c in ("district_encoded", "district_type_encoded", "district_median_price_sqm", "district_price_trend_slope"):
        assert f'"{c}"' in src.split("_CV_TARGET_AGG")[1].split("def _cv_unseen")[0]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    riyadh = readme.split("### Riyadh")[1].split("###")[0]
    assert "OOF MedAPE | 8.7%" not in riyadh and "no price history" in riyadh


def test_L43_site_shows_deed_error_and_both_cv_figures(client):
    """L-43 on the site: /metrics and /riyadh/stats must not serve the leaky OOF (8.7%), and the result card's typical
    error for a district without its own deed figure is a single deed's error (~23%), not the 15.6% of district
    cells (riyadh_accuracy.json ← build_riyadh_accuracy.py)."""
    import json as _json

    import api.main as M
    acc = _json.loads((ROOT / "data/processed/riyadh_accuracy.json").read_text(encoding="utf-8"))
    meta = M._scorer._riyadh_meta
    riy = client.get("/metrics").json()["riyadh"]
    assert riy["oof_medape"] == acc["cv_unseen_district"]["medape_pct"] > 15
    assert riy["oof_medape"] != meta["oof_medape_pct"] and riy["deed_medape"] == acc["deeds"]["medape_pct"]
    # the in-fold CV keeps the district's own earlier prices; the no-history figure is served next to it
    assert riy["cv_no_history_medape"] == acc["cv_no_history"]["medape_pct"] > riy["oof_medape"]
    assert client.get("/riyadh/stats").json()["overview"]["oof_medape"] == riy["oof_medape"]
    r = client.post("/predict/riyadh", json={"latitude": 24.7931, "longitude": 46.8776,      # Al-Nadwa: < 20 2026 deeds
                                              "property_type": "apartment", "area_sqm": 150}).json()
    if r["district_ar"] in meta.get("district_medape", {}):
        pytest.skip("Al-Nadwa now has its own deed figure; pick a district outside district_medape")
    assert r["medape_pct"] == acc["deeds"]["by_type"]["apartment"]["medape_pct"] != meta["holdout_medape_pct"]



def test_L44_riyadh_pit_index_crossfit_and_nohistory_cv(client):
    """L-44 (audit 2026-12-21): (1) point-in-time deed scores roll the GASTAT index only to the latest quarter
    published before the deed's quarter, never to today's; (2) the deed error and district_medape use a size
    adjustment fitted on the other quarters (cross-fit), not on the same deeds; (3) the no-history CV also hides the
    plots model's time-adjusted price; (4) /metrics reports the plots model's feature count."""
    import json as _json
    pit = (ROOT / "scripts/serving_fits/score_riyadh_deals_pit.py").read_text(encoding="utf-8")
    assert 'meta["serving_lags_asof_quarter"] = last' in pit and "M._riyadh_index_log = lambda _today, _q=int(q)" in pit
    import api.main as M
    for q, last in ((20261, 20254), (20262, 20261)):        # lags end the quarter before the deed: no roll-forward
        saved = M._scorer._riyadh_meta.get("serving_lags_asof_quarter")
        try:
            M._scorer._riyadh_meta["serving_lags_asof_quarter"] = last
            assert M._riyadh_index_log(q) == 0.0
        finally:
            M._scorer._riyadh_meta["serving_lags_asof_quarter"] = saved
    for f in ("build_riyadh_accuracy.py", "fit_riyadh_district_medape.py"):
        assert "A.crossfit_pred(p)" in (ROOT / "scripts/serving_fits" / f).read_text(encoding="utf-8")
    acc = _json.loads((ROOT / "data/processed/riyadh_accuracy.json").read_text(encoding="utf-8"))
    assert acc["deeds"]["medape_pct"] != acc["deeds"]["in_sample_medape_pct"]
    src = (ROOT / "training/train_riyadh_stack.py").read_text(encoding="utf-8")
    lag = src.split("_CV_LAG = [")[1].split("]")[0]
    assert all(f'"{c}"' in lag for c in ("log_ta_timeadj_psqm", "ta_log_ratio", "ta_last_n"))
    riy = client.get("/metrics").json()["riyadh"]
    plots = (M._scorer._riyadh_meta.get("plots_model") or {}).get("feature_names")
    if plots:
        assert riy["plots_n_features"] == len(plots)


def test_L45_outlier_filter_never_drops_test_deeds():
    """L-45 (2026-12-22): the cleaners' 1.5xIQR price filter (per district x type / year, computed on a set that holds
    the test deeds) dropped test deeds by their own price, so deed MedAPE and range coverage were measured on the easy
    deeds only (Jeddah 14.04 vs 15.33% on every deed; Riyadh 22.78 vs 24.25%). Training keeps the filter; every test,
    point-in-time and range fit uses all deeds, the outliers flagged `iqr_out`."""
    import json as _json
    import pandas as _pd
    # Riyadh: the cleaner writes its outliers apart, the PIT scores include them, ranges are not trimmed
    clean = (ROOT / "scripts/data_riyadh/clean_moj_deeds.py").read_text(encoding="utf-8")
    assert "riyadh_moj_deeds_iqr_outliers.csv" in clean
    pit = (ROOT / "scripts/serving_fits/score_riyadh_deals_pit.py").read_text(encoding="utf-8")
    assert "DEEDS_IQR" in pit and "iqr_out" in pit
    raw = ROOT / "data/processed/riyadh_moj_pit_preds_raw.csv"
    if raw.exists():
        p = _pd.read_csv(raw, usecols=["iqr_out"])
        assert p.iqr_out.astype(bool).sum() > 0
    src = (ROOT / "scripts/serving_fits/fit_conformal_riyadh.py").read_text(encoding="utf-8")
    assert "def market_deals(p: pd.DataFrame, iqr_trim: bool = False)" in src
    acc = _json.loads((ROOT / "data/processed/riyadh_accuracy.json").read_text(encoding="utf-8"))["deeds"]
    assert acc["n_iqr_outliers"] > 0 and acc["medape_pct"] > acc["clean_deeds_medape_pct"]
    # Jeddah: headline = served style on every deed; small range buckets borrow their type's residuals
    tr = (ROOT / "training/train_jeddah_stack.py").read_text(encoding="utf-8")
    assert '("served_all_deeds", P_all, ya, ma, base_a)' in tr and "if len(s) < MIN_GROUP:" in tr
    assert 'row("all", "served_all_deeds")' in tr
    jm = _json.loads((ROOT / "models/jeddah_meta.json").read_text(encoding="utf-8"))
    assert jm["holdout_n_iqr_outliers"] > 0
    assert jm["holdout_medape_pct"] > jm["holdout_medape_clean_deeds_pct"]
    assert all(v["n"] >= 100 for v in jm["ranges"].values())


def test_L46_riyadh_ranges_follow_district_dispersion_point_in_time():
    """L-46 (2026-12-22): after L-45 every Riyadh range was ±84% and every type read "low". The range group is now
    type x the district's own price dispersion over earlier quarters of deeds (stale lags: own calibrated group);
    calibration uses only quarters before each deed, serving the latest quarters."""
    import json as _json
    import sys as _sys

    import numpy as np
    import pandas as _pd
    _sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
    import fit_conformal_riyadh as C
    d = _pd.DataFrame({"district_ar": ["a"] * 6, "ptype": ["apartment"] * 6, "lp": [1.0, 1.1, 1.2, 1.3, 1.4, 9.0],
                       "qi": [100, 100, 101, 102, 103, 104]})
    assert C.dispersion(d, 104)["a|apartment"][0] == 5          # the deed's own quarter (104) is never read
    assert C.dispersion(d, 105)["a|apartment"][0] == 4          # 4-quarter window
    doc = _json.loads((ROOT / "data/processed/conformal_riyadh.json").read_text(encoding="utf-8"))
    disp, qt = doc["district_dispersion"], doc["quantiles"]
    assert set(disp["cuts"]) == {"apartment", "residential_plot"} and len(disp["cells"]) > 100
    for t in disp["cuts"]:
        assert all(f"{t}|{g}" in qt for g in ("d0", "d1", "d2", "stale"))
    chk = doc["temporal_check"]["mondrian_type_dispersion_recency"]
    assert chk["coverage"] >= 0.77
    assert chk["coverage"] < doc["temporal_check"]["mondrian_type_tier_recency"]["coverage"] + 0.01
    import api.main as M
    calm = next(k for k, v in disp["cells"].items() if k.endswith("|apartment") and v[0] >= 5 and v[1] < disp["cuts"]["apartment"][0])
    wide = next(k for k, v in disp["cells"].items() if k.endswith("|apartment") and v[0] >= 5 and v[1] >= disp["cuts"]["apartment"][1])
    w = lambda k, **kw: M._riyadh_interval(5000, "apartment", district=k.split("|")[0], **kw)[4]  # noqa: E731
    assert w(calm) < w(wide)
    assert M._riyadh_interval(2000, "apartment", district=calm.split("|")[0])[4] == w(calm)   # tier plays no part
    assert abs(w(calm, stale=True) - 2 * np.sinh(qt["apartment|stale"])) < 1e-9          # no stale factor on top


def test_L47_metrics_report_the_ranges_and_cities_serving_uses(client):
    """L-47 (2026-12-23): after L-46 /metrics kept reading the old type x tier ranges (84.6% / +-84.2%) while serving
    used type x district dispersion (81.9% / +-87.2%), and Jeddah (live since 2026-12-19) was missing from /metrics
    and the analytics page."""
    m = client.get("/metrics").json()
    t = json.loads((ROOT / "data/processed/conformal_riyadh.json").read_text(encoding="utf-8"))["temporal_check"]
    assert "mondrian_type_dispersion_recency" in t
    assert m["live_accuracy"]["ranges"]["riyadh"]["coverage_pct"] == round(t["mondrian_type_dispersion_recency"]["coverage"] * 100, 1)
    if (ROOT / "models/jeddah_stack.pkl").exists():
        jm = json.loads((ROOT / "models/jeddah_meta.json").read_text(encoding="utf-8"))
        assert m["jeddah"]["deed_medape"] == jm["holdout_medape_pct"] and m["jeddah"]["version"] == jm["model_version"]
        assert "jeddah_deeds" in {r["id"] for r in m["live_accuracy"]["rows"]} and "jeddah" in m["live_accuracy"]["ranges"]
    page = (ROOT / "frontend/charts.html").read_text(encoding="utf-8")
    assert "la_jeddah_deeds" in page and "c.jeddah" in page


def test_L48_review_fixes():
    """L-48 (2026-12-23): Suhail-free district table, PIT deeds scored in their own quarter, no literal year cap,
    Jeddah month inside the serving quarter, no unverifiable thesis references."""
    import datetime as dt

    src = (ROOT / "scripts/data_riyadh/build_riyadh_market_tables.py").read_text(encoding="utf-8")
    body = src.split("def build_district_quarter", 1)[1].split("\ndef ", 1)[0]
    assert 'd.source == "moj"' in body, "district x quarter medians must use MOJ deeds only"
    pit = (ROOT / "scripts/serving_fits/score_riyadh_deals_pit.py").read_text(encoding="utf-8")
    assert '"quarter": int(q) % 10' in pit and '"year": int(q) // 10' in pit, "PIT deeds must be scored in their own quarter"
    main = (ROOT / "api/main.py").read_text(encoding="utf-8")
    assert "min(req.year or now.year, 2025)" not in main and "holdout_cutoff_quarter_id" in main
    from models.jeddah import serve_month
    assert serve_month(20264, dt.date(2026, 12, 23)) == 12
    assert serve_month(20264, dt.date(2027, 2, 1)) == 12 and serve_month(20264, dt.date(2026, 8, 1)) == 10
    paper = (ROOT / "docs/thaman_paper.tex").read_text(encoding="utf-8")
    assert "alotaibi2021" not in paper and "cbre2024" not in paper and "45--60 days" not in paper
    assert "64538" in paper and "3214" not in paper


def test_L49_request_guards(client):
    """L-49 (2026-12-23, security review): bad numbers get 422 (not a 500 that leaked library paths), errors are
    generic, /market/comps stays inside NYC, bodies are capped, the Space rate-limits, runs non-root, pins Actions."""
    import asyncio

    from api.guards import BodyLimit, RateLimit
    import api.main as M

    nyc = {"latitude": 40.69, "longitude": -73.94, "gross_square_feet": 1800, "building_age": 50, "bldgclass": "A1",
           "borough": 3, "numfloors": 2, "residential_units": 1}
    for bad in ({"gross_square_feet": 1e308}, {"bldgclass": "A" * 1000}, {"numfloors": 1e9}, {"residential_units": 10**12}):
        assert client.post("/predict", json={**nyc, **bad}).status_code == 422
    riy = {"latitude": 24.71, "longitude": 46.67, "property_type": "apartment", "area_sqm": 100}
    assert client.post("/predict/riyadh", json={**riy, "area_sqm": 1e308}).status_code == 422
    for city, typ in (("riyadh", "apartment"), ("nyc", "A1"), ("jeddah", "apartment")):
        lat, lon = {"riyadh": (24.71, 46.67), "nyc": (40.69, -73.94), "jeddah": (21.58, 39.17)}[city]
        for v in ("nan", "inf", "abc"):
            r = client.post(f"/api/{city}/predict?explain=false",
                            json={"latitude": lat, "longitude": lon, "property_type": typ, "values": {"area": v}})
            assert r.status_code == 422, (city, v, r.status_code)
    assert client.get("/market/comps", params={"lat": 24.71, "lon": 46.67}).status_code == 422
    assert M._ZIP_RE.match("11216") and M._ZIP_RE.match("11216-1234")
    assert not any(M._ZIP_RE.match(z) for z in ("112160", "1121", "11216' OR '1'='1", "SW1A 1AA"))
    src = (ROOT / "api/main.py").read_text(encoding="utf-8")
    assert 'detail=f"Model prediction failed: {e}"' not in src and '"error": str(e)' not in src

    async def ok(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def call(app, body=b"{}", method="POST", path="/predict"):
        out, msgs = {}, [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            return msgs.pop(0) if msgs else {"type": "http.disconnect"}

        async def send(m):
            if m["type"] == "http.response.start":
                out["status"] = m["status"]
        scope = {"type": "http", "method": method, "path": path, "client": ("1.2.3.4", 1),
                 "headers": [(b"content-length", str(len(body)).encode())]}
        asyncio.run(app(scope, receive, send))
        return out["status"]

    assert call(BodyLimit(ok, max_bytes=100), b"x" * 101) == 413 and call(BodyLimit(ok, max_bytes=100), b"x" * 50) == 200
    rl = RateLimit(ok, per_minute=2)
    assert [call(rl) for _ in range(3)] == [200, 200, 429]
    assert call(rl, method="GET", path="/layers/nta") == 200            # map tiles and layers are not limited
    assert RateLimit(ok, per_minute=0).limit == 0                         # off by default (local scripts)
    docker = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER user\n" in docker and "THAMAN_RATE_LIMIT=" in docker
    wf = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    assert not re.search(r"uses: [\w./-]+@v\d", wf), "GitHub Actions must be pinned to a commit SHA"


def test_L50_rate_limit_per_visitor():
    """L-50 (2026-12-23): the Space's last X-Forwarded-For hop is its own proxy, so one shared counter blocked every
    visitor. The client is the first public hop from the right (internal and trusted hops skipped, nothing left of it
    read); an unknown client is let through, never counted under a shared key."""
    import asyncio

    from api.guards import RateLimit, client_ip, header_shape

    def sc(xff=None, sock=("10.0.0.9", 1)):
        return {"type": "http", "method": "POST", "path": "/predict", "client": sock,
                "headers": [(b"x-forwarded-for", xff.encode())] if xff is not None else []}

    assert client_ip(sc("1.1.1.1, 10.0.0.5")) == "1.1.1.1"                  # visitor, then the internal proxy hop
    assert client_ip(sc("6.6.6.6, 1.1.1.1, 10.0.0.5")) == "1.1.1.1"         # a forged left hop is never read
    assert client_ip(sc("1.1.1.1, 100.64.3.2, 172.16.0.1")) == "1.1.1.1"    # CGNAT and private hops skipped
    assert client_ip(sc("[2606:4700::1111]:443, 10.0.0.5")) == "2606:4700::1111"
    assert client_ip(sc(None, ("8.8.8.8", 5))) == "8.8.8.8"                  # direct connection, public peer
    for unknown in (sc(None), sc("10.1.1.1, 172.16.0.1"), sc("garbage, 10.0.0.1"), sc(None, ("testclient", 1))):
        assert client_ip(unknown) is None
    from api.guards import _trusted
    assert client_ip(sc("1.1.1.1, 18.235.42.52"), _trusted("18.235.0.0/16")) == "1.1.1.1"
    assert header_shape(sc("1.1.1.1, 10.0.0.5")) == "xff=[public,internal] socket=internal"
    assert "1.1.1.1" not in header_shape(sc("1.1.1.1, 10.0.0.5"))           # the log line carries no address

    async def ok(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    def call(app, scope):
        out = {}

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(m):
            if m["type"] == "http.response.start":
                out["status"] = m["status"]
        asyncio.run(app(scope, receive, send))
        return out["status"]

    rl = RateLimit(ok, per_minute=2)
    a, b = sc("1.1.1.1, 10.0.0.5"), sc("8.8.4.4, 10.0.0.5")
    assert [call(rl, a) for _ in range(3)] == [200, 200, 429]
    assert call(rl, b) == 200                                                # another visitor keeps their own budget
    assert [call(rl, sc("10.1.1.1")) for _ in range(5)] == [200] * 5 and rl.unknown == 5


def test_L51_raw_nan_body_is_422(client):
    """L-51 (2026-12-23): a bare NaN / Infinity literal in the JSON body gets 422 on every predict route, not a 500
    from echoing the refused value."""
    bodies = {
        "/predict/riyadh": '{"latitude":24.7136,"longitude":46.6753,"property_type":"apartment","area_sqm":%s}',
        "/predict": '{"latitude":%s,"longitude":-73.94,"gross_square_feet":2000,"building_age":100,"bldgclass":"A1",'
                    '"borough":3,"numfloors":2,"residential_units":1}',
        "/api/riyadh/predict": '{"latitude":%s,"longitude":46.6753,"property_type":"apartment","values":{"area":150}}',
        "/api/jeddah/predict": '{"latitude":21.58,"longitude":%s,"property_type":"apartment","values":{"area":180}}',
        "/batch/riyadh": '[{"latitude":24.7136,"longitude":46.6753,"property_type":"apartment","area_sqm":%s}]',
        "/batch/jeddah": '[{"latitude":21.58,"longitude":39.17,"property_type":"apartment","area_sqm":%s}]',
    }
    for path, tpl in bodies.items():
        for lit in ("NaN", "Infinity", "-Infinity"):
            r = client.post(path, content=(tpl % lit).encode(), headers={"content-type": "application/json"})
            assert r.status_code == 422, (path, lit, r.status_code)
            assert isinstance(r.json()["detail"], list)


def test_L52_landing_tiles_labelled(client):
    """L-52 (2026-12-26): every landing-card figure exists, is labelled with what it was measured on, and the page
    names all three cities."""
    import json as _json

    en = _json.loads((ROOT / "frontend/shared/i18n/en.json").read_text(encoding="utf-8"))["landing"]
    ar = _json.loads((ROOT / "frontend/shared/i18n/ar.json").read_text(encoding="utf-8"))["landing"]
    want = {"nyc": {"nyc_test", "nyc_live"}, "riyadh": {"riyadh_cells", "riyadh_deeds"}, "jeddah": {"jeddah_deeds"}}
    for city, ids in want.items():
        tiles = client.get(f"/api/{city}/meta").json()["model"]["tiles"]
        assert ids <= {x["id"] for x in tiles}, (city, tiles)
        assert all(x["value"] is not None for x in tiles)
        assert all(x["id"] in en["tile"] and x["id"] in ar["tile"] for x in tiles)
    assert "r2" not in {x["id"] for x in client.get("/api/jeddah/meta").json()["model"]["tiles"]}
    assert "Jeddah" in en["lead"] and "جدة" in ar["lead"]
    assert "m.model.r2" not in (ROOT / "frontend/landing.html").read_text(encoding="utf-8")

