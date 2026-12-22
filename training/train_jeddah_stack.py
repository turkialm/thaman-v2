"""Jeddah Stack v1 ("typed" recipe of the Jeddah prototype v10). Open data only: MOJ sale deeds, REGA indicators,
OSM district polygons (ODbL).

The data preparation is the prototype's (thaman-dataplan-wt research_notes/city_expansion/jeddah/prototype,
jeddah_model.py + jeddah_model_v2.py, set JEDDAH_PROTO to its folder): MOJ residential single-property deeds of
Jeddah, cleaned and matched to an OSM district, a price-free type labeller (apartment vs plot, trained on the
2023 Q1 file, the only quarter that carries the MOJ type, with a REGA district apartment-share prior), point-in-time
district x type lags. "typed" = the v10 feature list without the all-type lags (dlag4, dlag4_n, city_all_lag1).
Target log SAR/m2; stack LightGBM + XGBoost + CatBoost, Ridge meta on 5-fold GroupKFold (district) out-of-fold
predictions.

Serving differs from training in one known way: rel_area and log_n_dq use the deed's own quarter in training
(district median area and deed count of that quarter); a request has no quarter of its own yet, so serving reads
them from the last quarter with data. `check` measures that served-style error next to the training-style one.

  JEDDAH_PROTO=... python training/train_jeddah_stack.py check   # 6 seeds, splits B and C, both styles; ranges
  JEDDAH_PROTO=... python training/train_jeddah_stack.py fit     # final model on all deeds; writes the artefacts

Outputs (fit): models/jeddah_stack.pkl (models, meta, labeller), models/jeddah_meta.json (serving tables, ranges,
metrics), data/processed/jeddah_districts.geojson (district polygons + map stats),
data/processed/coverage_outline_jeddah.geojson.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shapely
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
PROTO = Path(os.environ.get("JEDDAH_PROTO", "~/Desktop/THAMAN/thaman-dataplan-wt/research_notes/city_expansion/jeddah/prototype")).expanduser()
sys.path.insert(0, str(PROTO.parent / "scripts"))
sys.path.insert(0, str(PROTO))
import jeddah_model as V1  # noqa: E402
import jeddah_model_v2 as V2  # noqa: E402
import jeddah_report as J  # noqa: E402

sys.path.insert(0, str(ROOT))
from models.jeddah import FEATS, LAB_FEATS, TYPES, feature_row, next_q  # noqa: E402

MODEL_VERSION = "jeddah_v1_l1"
SEEDS = [42, 7, 2026, 1, 2, 3]
CHECK_SPLITS = {"B_2026Q1": (20254, [20261]), "C_2026Q2Q3": (20261, [20262, 20263])}
OUT_CHECK = Path(os.environ["JEDDAH_OUT"]) if os.environ.get("JEDDAH_OUT") else ROOT / "research_notes" / "jeddah_launch_2026-12"
# Loss (2026-12-22, research_notes/median_loss_2026-12): the base models fit log SAR/m2 by L1 (conditional median),
# adopted on 6 seeds served style on every deed (2026 Q1 14.48 -> 13.97%, Q2-Q3 15.33 -> 15.09%, better on every
# seed). JEDDAH_LOSS=l2 = the v1 squared error; huber = squared within HUBER_DELTA log units, L1 beyond.
LOSS = os.environ.get("JEDDAH_LOSS", "l1")
HUBER_DELTA = float(os.environ.get("HUBER_DELTA", "0.15"))


def base_models(seed):
    ms = V1.models(seed)
    if LOSS == "l1":
        ms[0].set_params(objective="l1")
        ms[1].set_params(objective="reg:absoluteerror")
        ms[2].set_params(loss_function="MAE")
    elif LOSS == "huber":
        ms[0].set_params(objective="huber", alpha=HUBER_DELTA)
        ms[1].set_params(objective="reg:pseudohubererror", huber_slope=HUBER_DELTA)
        ms[2].set_params(loss_function=f"Huber:delta={HUBER_DELTA}")
    elif LOSS not in ("", "l2"):
        raise SystemExit(f"unknown JEDDAH_LOSS={LOSS}")
    return ms
EVIDENCE = ("fresh", "thin")          # range buckets: lag_age == 1 and lag4_n >= 10, else thin
MIN_GROUP = 100                       # a range bucket with fewer residuals uses its type's residuals (L-45)


# ───────────────────────── data (prototype pipeline) ─────────────────────────
def build():
    log = {}
    d, m = V2.load(log)
    rega = V2.rega_tables(m)
    d["month"] = d.date.dt.month
    d = V1.lab_features(d)
    d["share_apt_prior"] = V2.share_prior(rega, d)
    d = V2.labeller(d, rega, log)
    d = V1.lags(d)
    return d, m, rega, log


def build_with_outliers():
    """The same pipeline with the IQR outliers kept and flagged (`iqr_out`). L-45: the prototype's IQR filter is
    computed per district x year from deeds that include the test deeds themselves, so dropping test deeds with it
    uses their own price; a real request is never filtered. Training keeps the filtered deeds (`build`); test
    deeds and range residuals come from here (served-style features only, from the clean tables)."""
    orig = J.flag

    def flag_keep(x):
        x = orig(x)
        x["iqr_out"] = x.iqr_outlier.copy()
        x["clean"] = x["clean"] | x.iqr_outlier
        return x
    J.flag = flag_keep
    try:
        log = {}
        d, _ = V2.load(log)
    finally:
        J.flag = orig
    d["month"] = d.date.dt.month
    d = V1.lab_features(d)
    return d


def test_deeds(da, rega, lab, test_q, tables):
    """Test deeds of `test_q` with IQR outliers kept; type = MOJ type if present, else the production labeller."""
    te = da[da.quarter_id.isin(test_q) & da.district.isin(tables["districts"])].copy()
    te["share_apt_prior"] = V2.share_prior(rega, te)
    p = lab.predict_proba(te[LAB_FEATS].to_numpy(float))[:, 1]
    te["type"] = np.where(te.true_type.eq("apartment"), "apartment",
                          np.where(te.true_type.isin(["plot", "villa"]), "plot", np.where(p >= 0.5, "apartment", "plot")))
    return te


def fit_labeller(d):
    """The prototype's labeller (with REGA prior), refitted on the same rows with the same settings."""
    from lightgbm import LGBMClassifier
    lab = d[d.true_type.notna()]
    clf = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
    clf.fit(lab[LAB_FEATS], lab.true_type.eq("apartment"))
    assert np.allclose(clf.predict_proba(d[LAB_FEATS])[:, 1], d.p_apt), "labeller refit differs from the prototype's"
    return clf


# ───────────────────────── serving tables (point in time) ─────────────────────────
def serving_tables(d, rega, cut):
    """Everything a request needs, from deeds of quarters <= cut only, as if the request were in next_q(cut)."""
    h = d[d.quarter_id <= cut]
    qs = sorted(h.quarter_id.unique())
    last, win = qs[-1], qs[-4:]
    q_serve = next_q(last)
    cell = h.groupby(["district", "type", "quarter_id"]).lp.agg(["median", "size"])
    cell_d = {k: (float(v["median"]), int(v["size"])) for k, v in cell.iterrows()}
    w = h[h.quarter_id.isin(win)]
    w4 = w.groupby(["district", "type"]).lp.agg(["median", "size"])
    city = {t: float(h[(h.quarter_id == last) & (h.type == t)].lp.median()) for t in TYPES}
    lastq = h[h.quarter_id == last]
    ref_last = lastq.groupby("district").log_area.median()
    n_last = lastq.groupby("district").size()
    ref_win = w.groupby("district").log_area.median()
    prior_rows = pd.DataFrame({"district": sorted(h.district.unique()), "quarter_id": q_serve})
    prior = dict(zip(prior_rows.district, V2.share_prior(rega, prior_rows)))
    loc = h.groupby("district")[["lat", "lon"]].first()
    districts = {}
    for ds in sorted(h.district.unique()):
        typ = {}
        for t in TYPES:
            v1 = cell_d.get((ds, t, last))
            age, age_q = None, None
            for back, q in enumerate(reversed(qs), start=1):
                v = cell_d.get((ds, t, q))
                if v and v[1] >= 3:
                    age, age_q = back, int(q)
                    break
            k = (ds, t)
            typ[t] = {"lag1": v1[0] if v1 else None, "lag1_n": v1[1] if v1 else None,
                      "lag4": float(w4.loc[k, "median"]) if k in w4.index else None,
                      "lag4_n": int(w4.loc[k, "size"]) if k in w4.index else 0,
                      "lag_age": age, "last_q": age_q}
        districts[ds] = {"lat": float(loc.loc[ds, "lat"]), "lon": float(loc.loc[ds, "lon"]),
                         "ref_log_area": float(ref_last.get(ds, ref_win.get(ds, w.log_area.median()))),
                         "n_last": int(n_last.get(ds, 0)),
                         "share_apt_prior": None if pd.isna(prior[ds]) else float(prior[ds]), "types": typ}
    return {"data_quarter": int(last), "serve_quarter": int(q_serve), "city_lag1": city, "districts": districts}


def served_frame(te, tables, lab):
    """Test deeds with features rebuilt the way the API builds them (tables from earlier quarters only)."""
    rows = [feature_row(tables, ds, t, a, mo) for ds, t, a, mo in zip(te.district, te.type, te.area, te.month)]
    f = pd.DataFrame(rows, index=te.index)
    f["p_apt"] = lab.predict_proba(f[LAB_FEATS].to_numpy(float))[:, 1]
    return f


# ───────────────────────── stack ─────────────────────────
def fit_stack(tr, seed):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    X, y, g = tr[FEATS].to_numpy(float), tr.lp.to_numpy(), tr.district.to_numpy()
    oof = np.zeros((len(tr), 3))
    for a, b in GroupKFold(5).split(X, y, g):
        for i, m in enumerate(base_models(seed)):
            oof[b, i] = m.fit(X[a], y[a]).predict(X[b])
    meta = Ridge(alpha=1.0).fit(oof, y)
    base = [m.fit(X, y) for m in base_models(seed)]
    oof_medape = float(np.median(np.abs(np.exp(oof @ meta.coef_ + meta.intercept_ - y) - 1)) * 100)
    return {"models": base, "meta": meta, "oof_medape": oof_medape}


def stack_predict(st, X):
    X = np.asarray(X, float)
    return st["meta"].predict(np.column_stack([m.predict(X) for m in st["models"]]))


def medape(p, y):
    return float(np.median(np.abs(p / y - 1)) * 100)


def pe(p, y, k):
    """PE_k: share of predictions within k% of the sale price (IAAO / AVM benchmark convention)."""
    return float(np.mean(np.abs(p / y - 1) <= k / 100) * 100)


def bucket(f):
    return np.where((f.lag_age == 1) & (f.lag4_n >= 10), "fresh", "thin")


# ───────────────────────── check: 6 seeds, training-style vs served-style ─────────────────────────
def check():
    t0 = time.time()
    d, m, rega, log = build()
    lab = fit_labeller(d)
    da = build_with_outliers()
    d = d[d.quarter_id >= 20211].copy()
    OUT_CHECK.mkdir(parents=True, exist_ok=True)
    rows, resid = [], []
    for split, (cut, test_q) in CHECK_SPLITS.items():
        tr = d[d.quarter_id <= cut]
        te = d[d.quarter_id.isin(test_q)].copy()
        tables = serving_tables(d, rega, cut)
        sv = served_frame(te, tables, lab)
        ta = test_deeds(da, rega, lab, test_q, tables)                 # L-45: outliers kept (served style)
        sa = served_frame(ta, tables, lab)
        y, ya, oa = te.psqm.to_numpy(), ta.psqm.to_numpy(), ta.iqr_out.to_numpy()
        P_tr, P_sv, P_all, cv = [], [], [], []
        for s in SEEDS:
            st = fit_stack(tr, s)
            cv.append(st["oof_medape"])
            P_tr.append(np.exp(stack_predict(st, te[FEATS])))
            P_sv.append(np.exp(stack_predict(st, sv[FEATS])))
            P_all.append(np.exp(stack_predict(st, sa[FEATS])))
            print(split, s, f"{time.time() - t0:.0f}s", f"train-style {medape(P_tr[-1], y):.2f}", f"served {medape(P_sv[-1], y):.2f}",
                  f"all deeds {medape(P_all[-1], ya):.2f}", flush=True)
        P_tr, P_sv, P_all = np.array(P_tr), np.array(P_sv), np.array(P_all)
        base = np.exp(te.base.to_numpy())
        # simple baseline on all deeds, from the serving tables: district x type 4-quarter median, else the city lag
        base_a = np.exp(np.where(sa.lag4_n >= 3, sa.lag4, sa.city_lag1))
        for sg in ["apartment", "plot", "all"]:
            mk = np.ones(len(te), bool) if sg == "all" else (te.type == sg).to_numpy()
            ma = np.ones(len(ta), bool) if sg == "all" else (ta.type == sg).to_numpy()
            for style, P, yy, m_, b_ in (("training", P_tr, y, mk, base), ("served", P_sv, y, mk, base),
                                         ("served_all_deeds", P_all, ya, ma, base_a)):
                per = [medape(P[i][m_], yy[m_]) for i in range(len(SEEDS))]
                rows.append({"split": split, "segment": sg, "style": style, "n": int(m_.sum()), "model": np.mean(per),
                             "pe10": np.mean([pe(P[i][m_], yy[m_], 10) for i in range(len(SEEDS))]),
                             "pe20": np.mean([pe(P[i][m_], yy[m_], 20) for i in range(len(SEEDS))]),
                             "cv_oof_medape": np.mean(cv) if sg == "all" else np.nan,
                             "model_sd": np.std(per, ddof=1), "baseline": medape(b_[m_], yy[m_]),
                             "bias": float(np.median(np.log(P.mean(0)[m_] / yy[m_])) * 100),
                             "n_iqr_outliers": int((oa & ma).sum()) if style == "served_all_deeds" else 0,
                             **{f"s{s}": v for s, v in zip(SEEDS, per)}})
        if split.startswith("C"):
            resid = pd.DataFrame({"quarter_id": ta.quarter_id.to_numpy(), "type": ta.type.to_numpy(), "bucket": bucket(sa),
                                  "r": np.log(ya / P_all[0]), "iqr_out": oa})   # seed 42 = the served seed; all deeds
    r = pd.DataFrame(rows).round(2)
    _, cover_clean = fit_ranges(resid[~resid.iqr_out])
    r.to_csv(OUT_CHECK / "check_results.csv", index=False)
    resid.to_csv(OUT_CHECK / "check_residuals_C_served_seed42.csv.gz", index=False)
    ranges, cover = fit_ranges(resid)
    json.dump({"ranges": ranges, "coverage_Q3_fit_on_Q2": cover, "coverage_Q3_fit_on_Q2_clean_deeds_only": cover_clean,
               "ranges_from": "served-style residuals of all 2026 Q2-Q3 deeds, IQR outliers kept (L-45)", "labeller": {k: log[k] for k in log if k.startswith("label")},
               "minutes": round((time.time() - t0) / 60, 1)}, open(OUT_CHECK / "check_summary.json", "w"), ensure_ascii=False, indent=1)
    print(r[["split", "segment", "style", "n", "model", "model_sd", "baseline", "bias"]].to_string(index=False))
    print(json.dumps(cover, indent=1))


def fit_ranges(resid, level=0.80):
    """80% split-conformal ranges per type x evidence bucket from served-style residuals (log y/pred).
    Coverage is checked honestly: fit on 2026 Q2, count on 2026 Q3. Final table uses Q2 + Q3. A bucket with fewer
    than MIN_GROUP residuals uses its type's (L-45: apartment|thin had 53)."""
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2

    def table(x):
        out = {}
        for t in TYPES:
            for b in EVIDENCE:
                s = x[(x.type == t) & (x.bucket == b)].r
                if len(s) < MIN_GROUP:
                    s = x[x.type == t].r
                out[f"{t}|{b}"] = {"lo": float(s.quantile(lo_q)), "hi": float(s.quantile(hi_q)), "n": int(len(s))}
        return out
    q2, q3 = resid[resid.quarter_id == 20262], resid[resid.quarter_id == 20263]
    t2 = table(q2)
    cover = {}
    for t in TYPES:
        for b in EVIDENCE:
            s = q3[(q3.type == t) & (q3.bucket == b)].r
            k = f"{t}|{b}"
            cover[k] = {"n": int(len(s)), "coverage": round(float(((s >= t2[k]["lo"]) & (s <= t2[k]["hi"])).mean() * 100), 1) if len(s) else None}
    s3 = q3.r
    ok = np.zeros(len(q3), bool)
    for i, (t, b, v) in enumerate(zip(q3.type, q3.bucket, s3)):
        k = f"{t}|{b}"
        ok[i] = t2[k]["lo"] <= v <= t2[k]["hi"]
    cover["all"] = {"n": int(len(q3)), "coverage": round(float(ok.mean() * 100), 1)}
    w = {k: v["hi"] - v["lo"] for k, v in t2.items()}
    cover["median_half_width_pct"] = round(float(np.median([(math.exp(w[f"{t}|{b}"] / 2) - 1) * 100
                                                           for t, b in zip(q3.type, q3.bucket)])), 1)
    return table(resid), cover


# ───────────────────────── fit: final model + artefacts ─────────────────────────
def osm_names():
    el = json.load(open(V2.RAW / "osm_boundaries/jeddah_districts_osm.json"))["elements"]
    names = {}
    for e in el:
        nm = e["tags"].get("name:ar") or e["tags"].get("name")
        if nm:
            names.setdefault(J.key(nm), {"name_ar": e["tags"].get("name:ar") or nm, "name_en": e["tags"].get("name:en"),
                                         "osm_id": f"{e['type']}/{e['id']}"})
    return names


def district_layer(d, tables):
    """One feature per OSM polygon that belongs to a model district with deeds in the last 4 quarters."""
    P, names = V2.osm_polygons(), osm_names()
    last = tables["data_quarter"]
    win = sorted(d.quarter_id.unique())
    win = win[win.index(last) - 3: win.index(last) + 1]
    w = d[d.quarter_id.isin(win)]
    g4 = w.groupby(["district", "type"]).psqm
    psqm = g4.median()[g4.size() >= 10]          # map shows a type's median only with >= 10 deeds in 4 quarters
    n4 = w.groupby("district").size()
    deeds_n = d.groupby("district").size()
    owner = {}
    for ds in tables["districts"]:
        for k in ds.split("|"):
            if k in P and (k not in owner or k == ds or deeds_n[ds] > deeds_n[owner[k]]) and owner.get(k) != k:
                owner[k] = ds
    feats, polys = [], []
    for k, ds in sorted(owner.items()):
        if n4.get(ds, 0) < 5:
            continue
        g = P[k].buffer(0)
        if g.is_empty:
            continue
        polys.append(g)
        nm = names.get(k, {"name_ar": k, "name_en": None, "osm_id": None})
        props = {"name_ar": nm["name_ar"], "name_en": nm["name_en"], "osm_id": nm["osm_id"], "district": ds,
                 "apt_price_sqm": round(float(psqm.get((ds, "apartment"), np.nan)), 0) if (ds, "apartment") in psqm.index else None,
                 "plot_price_sqm": round(float(psqm.get((ds, "plot"), np.nan)), 0) if (ds, "plot") in psqm.index else None,
                 "deeds_1y": int(n4.get(ds, 0))}
        feats.append({"type": "Feature", "properties": props,
                      "geometry": json.loads(shapely.to_geojson(g.simplify(0.0001, preserve_topology=True)))})
    outline = unary_union([p.buffer(0.003) for p in polys]).buffer(-0.002).simplify(0.0008, preserve_topology=True)
    return {"type": "FeatureCollection", "features": feats}, {"type": "Feature", "properties": {"city": "jeddah"},
                                                                 "geometry": json.loads(shapely.to_geojson(outline))}


def check_metrics() -> dict:
    """Holdout metrics, ranges and coverage for the meta, from the latest `check` outputs. L-45: the headline is
    every 2026 Q2-Q3 deed (IQR outliers kept), served style; the clean-deed figure is kept next to it."""
    chk = json.load(open(OUT_CHECK / "check_summary.json"))
    res = pd.read_csv(OUT_CHECK / "check_results.csv")

    def row(sg, style):
        return res[(res.split == "C_2026Q2Q3") & (res.segment == sg) & (res["style"] == style)].iloc[0]
    seg = {t: {"medape_served": round(float(row(t, "served_all_deeds").model), 2),
               "medape_served_clean_deeds": round(float(row(t, "served").model), 2),
               "medape_training": round(float(row(t, "training").model), 2),
               "baseline_served": round(float(row(t, "served_all_deeds").baseline), 2)} for t in TYPES}
    a = row("all", "served_all_deeds")
    return {"holdout": "2026 Q2-Q3 MOJ deeds (split C: model trained through 2026 Q1), 6-seed mean, served-style, "
                       "IQR outliers kept (L-45)",
            "holdout_medape_pct": round(float(a.model), 2), "holdout_n": int(a.n),
            "holdout_n_iqr_outliers": int(a.n_iqr_outliers), "holdout_baseline_medape_pct": round(float(a.baseline), 2),
            "holdout_medape_clean_deeds_pct": round(float(row("all", "served").model), 2),
            "holdout_medape_training_style_pct": round(float(row("all", "training").model), 2),
            "segment_by_type": seg, "ranges": chk["ranges"], "range_coverage_Q3_fit_on_Q2": chk["coverage_Q3_fit_on_Q2"],
            "range_coverage_Q3_fit_on_Q2_clean_deeds_only": chk.get("coverage_Q3_fit_on_Q2_clean_deeds_only"),
            "labeller": chk["labeller"]}


def update_meta():
    """Rewrite only the metrics/ranges of models/jeddah_meta.json from the check outputs (model and tables unchanged)."""
    p = ROOT / "models/jeddah_meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    for k in ("holdout_medape_training_style_pct",):
        meta.pop(k, None)
    meta.update(check_metrics())
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print({k: meta[k] for k in ("holdout_medape_pct", "holdout_medape_clean_deeds_pct", "holdout_baseline_medape_pct", "holdout_n")})


def fit():
    t0 = time.time()
    d, m, rega, log = build()
    lab = fit_labeller(d)
    cut = int(d.quarter_id.max())
    tables = serving_tables(d, rega, cut)
    tr = d[d.quarter_id >= 20211]
    st = fit_stack(tr, 42)
    joblib.dump({"version": MODEL_VERSION, "feature_names": FEATS, "models": st["models"], "meta": st["meta"],
                 "labeller": lab, "labeller_features": LAB_FEATS}, ROOT / "models/jeddah_stack.pkl", compress=3)
    meta = {"model_version": MODEL_VERSION, "feature_names": FEATS, "labeller_features": LAB_FEATS,
            "trained_through_quarter": cut, "train_rows": int(len(tr)), "oof_medape_pct": round(st["oof_medape"], 2),
            **check_metrics(), "interval_level": 0.80, "tables": tables,
            "sources": ["MOJ open sale deeds 2020 Q1-2026 Q3 (open.data.gov.sa, KSA Open Data License)",
                        "REGA sales indicators (KSA Open Data License)", "OpenStreetMap district polygons (ODbL)"]}
    (ROOT / "models/jeddah_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    layer, outline = district_layer(d, tables)
    (ROOT / "data/processed/jeddah_districts.geojson").write_text(json.dumps(layer, ensure_ascii=False, separators=(",", ":")))
    (ROOT / "data/processed/coverage_outline_jeddah.geojson").write_text(json.dumps(outline, separators=(",", ":")))
    print(f"fit done {time.time() - t0:.0f}s; districts {len(tables['districts'])}, layer {len(layer['features'])}, "
          f"oof {st['oof_medape']:.2f}")


if __name__ == "__main__":
    {"check": check, "fit": fit, "meta": update_meta}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
