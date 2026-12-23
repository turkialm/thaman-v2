"""Jeddah Stack v1 serving (training: training/train_jeddah_stack.py). Open data only: MOJ deeds, REGA, OSM.

A request is priced as a deed of the quarter after the last quarter with data (meta["tables"]["serve_quarter"]):
  * the click is matched to an OSM district polygon; the model reads that district's representative point (as in
    training, where every deed sits at its district's point: MOJ deeds have no coordinates);
  * district x type lags (lag1, lag 4-quarter window, counts, lag age) and the city type lag come from the
    serving tables, built by the trainer from earlier quarters only (same rule as training);
  * rel_area / log_n_dq use the last quarter with data (training: the deed's own quarter; see the trainer);
  * the price-free labeller gives p_apt as in training; the type itself is the user's.
Explanations are exact stack SHAP (phi = sum_m w_m phi_m; Ridge meta is linear), summed into six groups.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TYPES = ("apartment", "plot")
BALAD = (21.4858, 39.1867)          # Al-Balad (historic centre)
FEATS = ["is_apt", "p_apt", "log_area", "rel_area", "lat", "lon", "dist_balad_km", "lag1", "lag1_n", "lag4", "lag4_n",
         "lag_age", "city_lag1", "rel_lag4_city", "month"]
LAB_FEATS = ["log_area", "rel_area", "area_int", "area_r5", "area_r25", "area_r100", "frac2", "log_n_dq", "lat", "lon",
             "share_apt_prior"]
GROUPS = {"jeddah_type": ["is_apt", "p_apt"], "jeddah_size": ["log_area", "rel_area"],
          "jeddah_location": ["lat", "lon", "dist_balad_km"],
          "jeddah_district_price": ["lag1", "lag1_n", "lag4", "lag4_n", "lag_age", "rel_lag4_city"],
          "jeddah_city_price": ["city_lag1"], "jeddah_month": ["month"]}
STALE_AFTER = 2                      # quarters: a district x type with no >= 3-deed quarter in the last 2 is stale


def prev_q(q: int, back: int = 1) -> int:
    y, k = divmod(int(q), 10)
    i = y * 4 + (k - 1) - back
    return (i // 4) * 10 + i % 4 + 1


def next_q(q: int) -> int:
    return prev_q(q, -1)


def _nan(v):
    return np.nan if v is None else float(v)


def feature_row(tables: dict, district: str, typ: str, area: float, month: int) -> dict:
    """Model + labeller inputs of one request (p_apt is added by the labeller)."""
    dd = tables["districts"][district]
    ty = dd["types"][typ]
    a = round(float(area), 2)
    log_area = math.log(area)
    lag4, city = _nan(ty["lag4"]), _nan(tables["city_lag1"][typ])
    return {"is_apt": int(typ == "apartment"), "log_area": log_area, "rel_area": log_area - dd["ref_log_area"],
            "lat": dd["lat"], "lon": dd["lon"],
            "dist_balad_km": float(np.hypot((dd["lat"] - BALAD[0]) * 111, (dd["lon"] - BALAD[1]) * 104)),
            "lag1": _nan(ty["lag1"]), "lag1_n": _nan(ty["lag1_n"]), "lag4": lag4, "lag4_n": float(ty["lag4_n"]),
            "lag_age": _nan(ty["lag_age"]), "city_lag1": city, "rel_lag4_city": lag4 - city, "month": int(month),
            "area_int": int(a % 1 == 0), "area_r5": int(a % 5 == 0), "area_r25": int(a % 25 == 0), "area_r100": int(a % 100 == 0),
            "frac2": round(round(a * 100) % 100 / 100, 2), "log_n_dq": math.log1p(max(dd["n_last"], 1)),
            "share_apt_prior": _nan(dd["share_apt_prior"])}


# Sizes the open deeds barely cover (research_notes/monotone_2026-12): 2026 Q2-Q3 deeds, served L1 model, 6 seeds:
# plots >= 5,000 m2 MedAPE 44.8% (23 deeds) vs 18.1% for all plots; apartments < 40 m2 have no test deed at all
# (1st percentile 71 m2; the form's minimum is 40 m2, so SMALL_APARTMENT only fires on direct calls). The price is
# unchanged; the warning reads the result as low confidence.
SMALL_APARTMENT_SQM = 40
LARGE_PLOT_SQM = 5000


def size_warning(typ: str, area: float) -> list:
    if typ == "apartment" and 0 < area < SMALL_APARTMENT_SQM:
        return ["SMALL_APARTMENT"]
    if typ == "plot" and area >= LARGE_PLOT_SQM:
        return ["JEDDAH_LARGE_PLOT"]
    return []


def serve_month(serve_q: int, today: dt.date | None = None) -> int:
    """Month of a request: today's while today is in the serving quarter (training: a deed's month always lies in its
    quarter), else the serving quarter's nearest month (its last month once the tables are older than today)."""
    today = today or dt.date.today()
    first = (int(serve_q) % 10 - 1) * 3 + 1
    q_today = today.year * 10 + (today.month - 1) // 3 + 1
    if q_today == int(serve_q):
        return today.month
    return first + 2 if q_today > int(serve_q) else first


def _q_label(q: int | None) -> str | None:
    return f"{q // 10} Q{q % 10}" if q else None


class JeddahModel:
    def __init__(self, root: Path = ROOT):
        import joblib
        import shapely
        from shapely.strtree import STRtree
        self.stack = joblib.load(root / "models/jeddah_stack.pkl")
        self.meta = json.loads((root / "models/jeddah_meta.json").read_text(encoding="utf-8"))
        assert self.stack["feature_names"] == FEATS == self.meta["feature_names"], "Jeddah feature list mismatch"
        self.tables = self.meta["tables"]
        gj = json.loads((root / "data/processed/jeddah_districts.geojson").read_text(encoding="utf-8"))
        self.props = [f["properties"] for f in gj["features"]]
        self.geoms = [shapely.from_geojson(json.dumps(f["geometry"])) for f in gj["features"]]
        self.tree = STRtree(self.geoms)
        self.version = self.meta["model_version"]

    # ── location ──
    def locate(self, lat: float, lon: float) -> dict | None:
        import shapely
        hits = [i for i in self.tree.query(shapely.Point(lon, lat), predicate="within")]
        return self.props[min(hits)] if hits else None

    # ── model ──
    def _predict_log(self, X: np.ndarray) -> float:
        m = self.stack["meta"]
        return float(m.predict(np.column_stack([b.predict(X) for b in self.stack["models"]]))[0])

    def _shap(self, X: np.ndarray):
        import xgboost as xgb
        from catboost import Pool
        lgb, xg, cb = self.stack["models"]
        parts = [lgb.predict(X, pred_contrib=True),
                 xg.get_booster().predict(xgb.DMatrix(X), pred_contribs=True),
                 cb.get_feature_importance(Pool(X), type="ShapValues")]
        w, b0 = self.stack["meta"].coef_, float(self.stack["meta"].intercept_)
        phi = sum(wi * p[0] for wi, p in zip(w, parts))
        return b0 + float(phi[-1]), phi[:-1]

    def predict(self, lat: float, lon: float, typ: str, area: float, explain: bool = True, month: int | None = None) -> dict:
        p = self.locate(lat, lon)
        if p is None:
            raise LookupError("outside Jeddah coverage")
        ds = p["district"]
        f = feature_row(self.tables, ds, typ, area, month or serve_month(self.tables["serve_quarter"]))
        lab = self.stack["labeller"]
        f["p_apt"] = float(lab.predict_proba(np.array([[f[k] for k in LAB_FEATS]], float))[:, 1][0])
        X = np.array([[f[k] for k in FEATS]], float)
        lp = self._predict_log(X)
        psqm = math.exp(lp)
        ty = self.tables["districts"][ds]["types"][typ]
        stale = ty["lag_age"] is None or ty["lag_age"] > STALE_AFTER
        bucket = "fresh" if ty["lag_age"] == 1 and ty["lag4_n"] >= 10 else "thin"
        rg = self.meta["ranges"][f"{typ}|{bucket}"]
        lo, hi = psqm * math.exp(rg["lo"]), psqm * math.exp(rg["hi"])
        out = {
            "predicted_price_sqm": round(psqm), "predicted_total_sar": round(psqm * area),
            "confidence_low_sar": round(lo * area), "confidence_high_sar": round(hi * area),
            "confidence_low_sqm": round(lo), "confidence_high_sqm": round(hi),
            "area_sqm": float(area), "district_ar": p["name_ar"], "district_en": p.get("name_en"),
            "model": "Jeddah Stack v1", "model_version": self.version,
            "medape_pct": self.meta["segment_by_type"][typ]["medape_served"],
            "interval_level": self.meta["interval_level"], "confidence_width": round(math.exp(rg["hi"]) - math.exp(rg["lo"]), 4),
            "valuation_warnings": (["JEDDAH_STALE_DISTRICT"] if stale else []) + size_warning(typ, float(area)),
            "valuation_notes": [], "district_data_quarter": _q_label(ty["last_q"]) if stale else None,
            "data_quarter": _q_label(self.tables["data_quarter"]),
            "spatial_features": {"dist_balad_m": round(f["dist_balad_km"] * 1000)},
            "explained": bool(explain), "top_drivers": [], "shap_base_value": None,
        }
        if explain:
            base, phi = self._shap(X)
            idx = {k: i for i, k in enumerate(FEATS)}
            val = {"jeddah_type": f["p_apt"], "jeddah_size": float(area), "jeddah_location": f["dist_balad_km"],
                   "jeddah_district_price": math.exp(f["lag4"]) if not math.isnan(f["lag4"]) else 0,
                   "jeddah_city_price": math.exp(f["city_lag1"]), "jeddah_month": f["month"]}
            drivers = [{"feature": g, "value": round(val[g], 2), "impact": round(float(sum(phi[idx[k]] for k in ks)), 6)}
                       for g, ks in GROUPS.items()]
            out["top_drivers"] = sorted(drivers, key=lambda r: -abs(r["impact"]))
            out["shap_base_value"] = round(math.exp(base) * area)
        return out
