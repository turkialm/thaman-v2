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


@pytest.mark.parametrize("layer,limit", [("nta", 500_000), ("district", 260_000), ("listings", 700_000)])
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
    assert src.count("_district_template(df)") >= 2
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
