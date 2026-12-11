"""
Exact SHAP attributions for a linear stack of tree models.

The stacks predict  f(x) = b + Σ_m w_m · g_m(x)  (Ridge meta-learner over XGBoost / LightGBM /
CatBoost base models, all in log1p(price) space).

Shapley values are linear in the game (Shapley 1953, linearity axiom), so for the stack

    φ_j(f) = Σ_m w_m · φ_j(g_m)          E[f] = b + Σ_m w_m · E[g_m]

and local accuracy carries over:  E[f] + Σ_j φ_j(f) = f(x).

Each φ(g_m) is path-dependent TreeSHAP (Lundberg et al., Nature Machine Intelligence 2020),
computed by the library that trained g_m, on the SAME tree range its predict() uses
(XGBoost: best_iteration from early stopping — using all trees breaks additivity by ~3e-2).

Cost: TreeSHAP is O(T·L·D²) per row (T trees, L leaves, D depth). For NYC the CatBoost model
(3000 symmetric trees, depth 8) dominates at ~145 ms; the base models run in parallel threads
(their C++ code releases the GIL), so wall time ≈ the slowest model, and identical inputs are
served from an LRU cache.

The previous explainer used CatBoost alone × its meta weight, i.e. ~26% (NYC) / ~66% (Riyadh)
of the attribution mass, which also inflated the reconstructed base value.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stack-shap")
_BG = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stack-shap-prefetch")   # never waits on itself


def tree_contributions(model, X: np.ndarray) -> np.ndarray:
    """TreeSHAP values of one fitted tree model: shape (n, p + 1), last column = E[g] (bias).

    Row sums equal model.predict(X) (local accuracy)."""
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    if isinstance(model, xgb.XGBModel):
        try:
            best = model.best_iteration          # set when trained with early stopping
            rng = (0, int(best) + 1)
        except AttributeError:
            rng = (0, 0)                         # all trees
        return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=rng)
    if isinstance(model, lgb.LGBMModel):
        # Booster.predict skips sklearn's feature-name check (catch_warnings is not thread-safe, so the
        # warning leaked under concurrent requests); it uses the same best iteration as LGBMModel.predict.
        return np.asarray(model.booster_.predict(X, pred_contrib=True))
    if isinstance(model, cb.CatBoost):
        return np.asarray(model.get_feature_importance(cb.Pool(X), type="ShapValues"))
    raise TypeError(f"unsupported base model {type(model).__name__}")


class StackExplainer:
    """φ(f) for f = intercept + Σ w_m g_m. Thread-safe; caches the last `cache_size` rows."""

    def __init__(self, models, weights, intercept: float, cache_size: int = 512):
        if len(models) != len(weights):
            raise ValueError("one weight per base model")
        self.models = list(models)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.intercept = float(intercept)
        self._cache: OrderedDict[bytes, tuple[np.ndarray, float]] = OrderedDict()
        self._size = cache_size
        self._lock = threading.Lock()
        self._pending: dict[bytes, Future] = {}

    def prefetch(self, x: np.ndarray) -> None:
        """Start explaining x in the background (price-first responses); explain_row then waits or hits the cache."""
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(1, -1)
        key = x.tobytes()
        with self._lock:
            if key in self._cache or key in self._pending:
                return
            self._pending[key] = _BG.submit(self._compute, key, x)

    def explain_row(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """x: (1, p). Returns (φ with shape (p,), E[f]) in the stack's output (log) space."""
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(1, -1)
        key = x.tobytes()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
            fut = self._pending.get(key)
        if fut is not None:
            return fut.result()
        return self._compute(key, x)

    def _compute(self, key: bytes, x: np.ndarray) -> tuple[np.ndarray, float]:
        try:
            return self._compute_uncached(key, x)
        finally:
            with self._lock:
                self._pending.pop(key, None)

    def _compute_uncached(self, key: bytes, x: np.ndarray) -> tuple[np.ndarray, float]:
        futures = [_POOL.submit(tree_contributions, m, x) for m in self.models]
        C = np.vstack([f.result()[0] for f in futures]).astype(np.float64)   # (M, p + 1)
        combined = self.weights @ C                                          # (p + 1,)
        out = (combined[:-1], self.intercept + float(combined[-1]))
        with self._lock:
            self._cache[key] = out
            if len(self._cache) > self._size:
                self._cache.popitem(last=False)
        return out
