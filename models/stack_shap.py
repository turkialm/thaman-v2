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
(3000 symmetric trees, depth 8) dominates: CatBoost's own ShapValues takes ~145 ms per row, so its
trees are exported once (JSON) and run through shap's C++ path-dependent TreeSHAP with the same
leaf weights as covers: ~57 ms, max abs difference 6e-10 (CatBoost's own path stays as the
fallback for models the export does not cover). The base models run in parallel threads, so wall
time ≈ the slowest model, and identical inputs are served from an LRU cache.

The previous explainer used CatBoost alone × its meta weight, i.e. ~26% (NYC) / ~66% (Riyadh)
of the attribution mass, which also inflated the reconstructed base value.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stack-shap")
_BG = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stack-shap-prefetch")   # never waits on itself
# Background explanations run their per-model jobs on their own pool: on the shared one a burst of
# prefetches queued ahead of a user's explanation (ledger L-22).
_BG_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="stack-shap-bg")


def tree_contributions(model, X: np.ndarray, fast: bool = True) -> np.ndarray:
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
        # shap's C++ holds the GIL (~57 ms on NYC) while CatBoost's own ShapValues (~145 ms) releases
        # it: background prefetches use CatBoost's path so concurrent price requests are not blocked.
        fn = _catboost_treeshap(model) if fast else None
        if fn is not None:
            return fn(X)
        return np.asarray(model.get_feature_importance(cb.Pool(X), type="ShapValues"))
    raise TypeError(f"unsupported base model {type(model).__name__}")


_CB_FAST: dict[tuple, object] = {}
_ACTIVE = [0]                      # foreground explanations in flight (all explainers)
_ACTIVE_LOCK = threading.Lock()
_CB_LOCK = threading.Lock()


def _catboost_treeshap(model):
    """Callable X -> (n, p + 1) equal to CatBoost ShapValues, or None if the model is not plain
    numeric oblivious trees. Built once per model (~2 s for 3000 trees)."""
    # Keyed by content, not id(): reloading the same model (every app start in tests) reuses the export.
    leaves = np.ascontiguousarray(model.get_leaf_values())
    key = (int(model.tree_count_), hashlib.sha1(leaves.tobytes()).hexdigest())
    with _CB_LOCK:
        if key in _CB_FAST:
            return _CB_FAST[key]
        _CB_FAST[key] = fn = _build_catboost_treeshap(model)
        return fn


def _build_catboost_treeshap(model):
    try:
        import shap
        fd, path = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            model.save_model(path, format="json")
            with open(path, encoding="utf-8") as f:
                J = json.load(f)
        finally:
            os.remove(path)
        fi = J.get("features_info", {})
        if set(fi) - {"float_features"} or "oblivious_trees" not in J:
            return None                                   # categorical / text / non-symmetric trees
        if any(f.get("nan_value_treatment", "AsIs") not in ("AsIs", "AsFalse", "Min")
               for f in fi.get("float_features", [])):
            return None                                   # NaN would not go left
        scale, bias = J.get("scale_and_bias", [1.0, [0.0]])
        bias = float(np.sum(bias))
        trees = []
        for t in J["oblivious_trees"]:
            sp = t["splits"]
            D = len(sp)
            L = 1 << D
            if any(x.get("split_type", "FloatFeature") != "FloatFeature" for x in sp):
                return None
            n = 2 * L - 1
            cl = -np.ones(n, np.int64)
            cr = -np.ones(n, np.int64)
            feat = -np.ones(n, np.int64)
            thr = np.zeros(n)
            val = np.zeros(n)
            cov = np.zeros(n)
            for node in range(L - 1):               # level k tests split D-1-k: x > border -> right
                j = D - 1 - int(np.log2(node + 1))
                cl[node], cr[node] = 2 * node + 1, 2 * node + 2
                feat[node] = sp[j]["float_feature_index"]
                thr[node] = sp[j]["border"]
            lv, lw = t["leaf_values"], t["leaf_weights"]
            for li in range(L):                     # leaf index = Σ_j bit_j << j
                node = 0
                for k in range(D):
                    node = 2 * node + 1 + ((li >> (D - 1 - k)) & 1)
                val[node] = lv[li]
                cov[node] = max(float(lw[li]), 1e-9)   # empty leaves: shap rejects zero cover
            for node in range(L - 2, -1, -1):
                a, b = cl[node], cr[node]
                cov[node] = cov[a] + cov[b]
                val[node] = (val[a] * cov[a] + val[b] * cov[b]) / cov[node]
            trees.append({"children_left": cl, "children_right": cr, "children_default": cl.copy(),
                          "features": feat, "thresholds": thr, "values": val[:, None],
                          "node_sample_weight": cov})
        ex = shap.TreeExplainer({"trees": trees}, feature_perturbation="tree_path_dependent")
        base = float(np.ravel(ex.expected_value)[0])

        def fn(X):
            phi = np.asarray(ex.shap_values(np.asarray(X, dtype=np.float32), check_additivity=False))
            return np.hstack([phi * scale, np.full((phi.shape[0], 1), base * scale + bias)])
        return fn
    except Exception:
        return None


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
        for m in self.models:                      # export CatBoost trees off the request path
            if type(m).__module__.startswith("catboost"):
                _BG.submit(_catboost_treeshap, m)

    def prefetch(self, x: np.ndarray) -> None:
        """Start explaining x in the background (price-first responses); explain_row then waits or hits the cache."""
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(1, -1)
        key = x.tobytes()
        with self._lock:
            if key in self._cache or key in self._pending:
                return
            self._pending[key] = _BG.submit(self._compute, key, x, False)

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

    def _compute(self, key: bytes, x: np.ndarray, fast: bool = True) -> tuple[np.ndarray, float]:
        try:
            return self._compute_uncached(key, x, fast)
        finally:
            with self._lock:
                self._pending.pop(key, None)

    def _compute_uncached(self, key: bytes, x: np.ndarray, fast: bool = True) -> tuple[np.ndarray, float]:
        # The fast CatBoost path holds the GIL for ~57 ms, stalling every other request; it is used
        # only when this is the sole FOREGROUND explanation in flight (4 concurrent callers: CatBoost's
        # own GIL-free path gives p95 265 ms, the fast one 317+ ms). Background prefetches (fast=False)
        # are GIL-free and nobody waits on them, so they neither count nor share the pool (ledger L-22:
        # counting them sent user explanations to the 183 ms path after a burst of price-only requests).
        background = not fast
        if not background:
            with _ACTIVE_LOCK:
                _ACTIVE[0] += 1
                fast = _ACTIVE[0] == 1
        try:
            pool = _BG_POOL if background else _POOL
            futures = [pool.submit(tree_contributions, m, x, fast) for m in self.models]
            C = np.vstack([f.result()[0] for f in futures]).astype(np.float64)   # (M, p + 1)
        finally:
            if not background:
                with _ACTIVE_LOCK:
                    _ACTIVE[0] -= 1
        combined = self.weights @ C                                          # (p + 1,)
        out = (combined[:-1], self.intercept + float(combined[-1]))
        with self._lock:
            self._cache[key] = out
            if len(self._cache) > self._size:
                self._cache.popitem(last=False)
        return out
