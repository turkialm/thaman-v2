"""Exact stack SHAP (models/stack_shap.py): local accuracy E[f] + Σφ = f(x) for both cities."""
import numpy as np
import pytest

import api.main as M
from models.stack_shap import StackExplainer, tree_contributions


@pytest.fixture(scope="module")
def scorer(client):          # client fixture loads the app (and the models) via lifespan
    return next(v for v in vars(M).values() if type(v).__name__ == "ThamanScorer")


def _rows(n_features, seed=0, n=8):
    # Perturb a real-scale vector: zeros + small positive noise keeps every tree path reachable.
    return np.random.default_rng(seed).random((n, n_features)).astype(np.float32)


def _stack(scorer, city):
    if city == "nyc":
        s = scorer._stack
        return [s["xgb_a"], s["xgb_b"], s["lgb"], s["cat"]], s["meta"]
    s = scorer._riyadh_stack
    return [s["xgb"], s["lgb"], s["cat"]], s["meta"]


def _predict(m, x):
    """predict() as the scorer calls it: LightGBM was fitted on named columns, so give it names."""
    names = getattr(m, "feature_name_", None)
    if names is not None and type(m).__module__.startswith("lightgbm"):
        import pandas as pd
        return m.predict(pd.DataFrame(x, columns=names))
    return m.predict(x)


@pytest.mark.parametrize("city", ["nyc", "riyadh"])
def test_local_accuracy_of_stack_attribution(scorer, city):
    models, meta = _stack(scorer, city)
    ex = StackExplainer(models, meta.coef_, meta.intercept_)
    p = models[0].n_features_in_
    for x in _rows(p):
        x = x.reshape(1, -1)
        f = float(meta.predict(np.column_stack([_predict(m, x) for m in models]))[0])
        phi, expected = ex.explain_row(x)
        assert phi.shape == (p,)
        assert abs(expected + phi.sum() - f) < 1e-3, city    # float32 tree outputs → ~1e-5 in practice


@pytest.mark.parametrize("city", ["nyc", "riyadh"])
def test_each_base_model_is_additive_on_its_predict_tree_range(scorer, city):
    models, _ = _stack(scorer, city)
    x = _rows(models[0].n_features_in_, seed=1, n=4)
    for m in models:   # XGBoost with early stopping must use best_iteration, not all trees
        assert np.abs(tree_contributions(m, x).sum(1) - _predict(m, x)).max() < 1e-3, type(m).__name__


def test_cache_returns_identical_result(scorer):
    models, meta = _stack(scorer, "riyadh")
    ex = StackExplainer(models, meta.coef_, meta.intercept_, cache_size=2)
    x = _rows(models[0].n_features_in_, n=1)
    a = ex.explain_row(x)
    b = ex.explain_row(x)
    assert a[0] is b[0] and a[1] == b[1]


def test_api_base_value_is_model_expectation(client, scorer):
    # With exact attributions the reconstructed base equals expm1(E[f]) × area (Riyadh: per-m² model).
    body = {"latitude": 24.7136, "longitude": 46.6753, "property_type": "villa", "area_sqm": 300}
    r = client.post("/predict/riyadh", json=body).json()
    ex = scorer._riyadh_shap_explainer
    expected_log = next(reversed(ex._cache.values()))[1]          # entry for this request
    assert r["shap_base_value"] == pytest.approx(np.expm1(expected_log) * 300, rel=1e-3)
    assert r["shap_base_value"] < r["predicted_total_sar"]
