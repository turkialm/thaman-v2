"""
Mondrian split-conformal prediction intervals with recency weights.

Score:     s_i = |log y_i − log ŷ_i|          (scale-free; the models are trained on log1p(price))
Interval:  [ŷ · e^{−q̂_g},  ŷ · e^{+q̂_g}]      (multiplicative, asymmetric in price)

Split conformal (Vovk et al. 2005; Lei et al. 2018): with n exchangeable calibration scores,
q̂ = s_(⌈(n+1)(1−α)⌉) gives  P(y ∈ C(x)) ≥ 1 − α  in finite samples, and ≤ 1 − α + 1/(n+1).
Mondrian (Vovk et al. 2003): computing q̂ separately per group g gives that guarantee *within*
each group, i.e. coverage does not hide behind easy segments.

Housing data drift, which breaks exchangeability. Weighted conformal (Barber, Candès, Ramdas &
Tibshirani, Ann. Statist. 2023): with weights w_i on calibration points, the coverage loss is
bounded by Σ_i w̃_i · d_TV(Z_i, Z_{n+1}); recent quarters are closer to the test distribution,
so w_i = ρ^{age_i} shrinks that bound. The test point carries weight w_{n+1} = 1 (newest).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def weighted_quantile(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    """Conformal quantile. Unweighted: the ⌈(n+1)(1−α)⌉-th order statistic. Weighted: smallest s with
    Σ_{s_i ≤ s} w̃_i ≥ 1 − α, where w̃ = w / (Σw + w_{n+1}) and w_{n+1} = 1. Returns +inf if unreachable."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return math.inf
    if weights is None:
        k = math.ceil((n + 1) * (1 - alpha))
        return float(np.sort(s)[k - 1]) if k <= n else math.inf
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(s)
    cw = np.cumsum(w[order]) / (w.sum() + 1.0)
    i = int(np.searchsorted(cw, 1 - alpha))
    return float(s[order][i]) if i < n else math.inf


def fit_mondrian(scores, groups, ages=None, alpha=0.2, rho=None, min_n=30, fallback=None) -> dict:
    """Quantile per group; groups with < min_n points fall back to fallback(group) then to all data."""
    scores, groups = np.asarray(scores, float), np.asarray(groups, dtype=object)
    w = None if rho is None or ages is None else np.power(rho, np.asarray(ages, float).max() - np.asarray(ages, float))
    pick = lambda m: weighted_quantile(scores[m], alpha, None if w is None else w[m])
    table = {"__all__": pick(np.ones(len(scores), bool))}
    for g in sorted(set(groups)):
        m = groups == g
        if m.sum() >= min_n:
            table[g] = pick(m)
    if fallback:
        for g in sorted(set(map(fallback, set(groups)))):
            m = np.array([fallback(x) == g for x in groups])
            if m.sum() >= min_n and g not in table:
                table[g] = pick(m)
    return table


class ConformalIntervals:
    """Loads a fitted table (JSON) and returns multiplicative intervals."""

    def __init__(self, path: str | Path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.alpha, self.table, self.meta = d["alpha"], d["quantiles"], d
        self.sep = d.get("group_sep", "|")

    def q(self, group: str) -> float:
        # most specific group first, then its prefix (e.g. "apartment|thin" → "apartment"), then all data
        for g in (group, group.split(self.sep)[0], "__all__"):
            if g in self.table and math.isfinite(self.table[g]):
                return float(self.table[g])
        return float(self.table["__all__"])

    def interval(self, yhat: float, group: str) -> tuple[float, float]:
        q = self.q(group)
        return yhat * math.exp(-q), yhat * math.exp(q)
