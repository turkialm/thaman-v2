"""
02_type_labeller.py: give every MOJ deed a type, open data only (v17, no Suhail; 2026-12-18).

MOJ deeds have no type outside 2023 Q1-Q3, and even there villas are recorded as plots. Without Suhail there
are no deal-level villa labels anywhere in open data, so only one stage is left:
  A) apartment vs not-apartment, trained on MOJ's own 2023 Q1-Q3 labels.
Non-apartments stay "plot" (plots and villas mixed, as v17's MOJ cells); villa/building evidence ("built")
comes from REGA's district x type indicators only (script 03).
Features use only the deal itself and its own district-quarter (no future data).

Checks printed:
  1) MOJ 2023 Q3 held out (trained on 2023 Q1-Q2)
  2) predicted apartment share on MOJ 2024Q1-2025Q1 vs REGA district x type deed counts (city and district)

  python 02_type_labeller.py --deals work/deals.csv.gz --rega ../data/rega_sales_district_type --out work/deals_typed.csv.gz
Output adds: p_apartment, p_built (0), p_plot, type_pred, type_final (= MOJ label if present, else type_pred), type_conf.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from common import load_rega_sales, norm

FEATS = ["log_area", "log_psqm", "log_price", "rel_psqm", "rel_area", "rel_q25", "rel_q75", "disp", "log_n_dq",
         "n_props", "is_comm", "lat", "lon"]
# Round-area flags were tried and dropped: Suhail areas are derived (price / psqm), so the flags
# mean different things in the two sources and hurt transfer to MOJ.
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    area = d.area.round(2)
    d["log_area"] = np.log(d.area)
    d["log_psqm"] = np.log(d.psqm)
    d["log_price"] = np.log(d.price)
    grp = [d.source, d.district_ar, d.quarter_id]
    d["rel_psqm"] = d.log_psqm - d.groupby(grp).log_psqm.transform("median")
    d["rel_area"] = d.log_area - d.groupby(grp).log_area.transform("median")
    g = d.groupby(grp).log_psqm
    d["rel_q25"] = d.log_psqm - g.transform(lambda x: x.quantile(0.25))
    d["rel_q75"] = d.log_psqm - g.transform(lambda x: x.quantile(0.75))
    d["disp"] = g.transform(lambda x: x.quantile(0.75) - x.quantile(0.25))
    d["log_n_dq"] = np.log1p(g.transform("size"))
    city = d.groupby([d.source, d.quarter_id]).log_psqm.transform("median")
    d["rel_psqm"] = d.rel_psqm.where(d.groupby(grp).log_psqm.transform("size") >= 5, d.log_psqm - city)
    d["area_r100"] = (area % 100 == 0).astype(int)
    d["area_r50"] = (area % 50 == 0).astype(int)
    d["area_r25"] = (area % 25 == 0).astype(int)
    d["area_int"] = (area % 1 == 0).astype(int)
    d["n_props"] = d.n_props.fillna(1)
    d["is_comm"] = (d.cls == "commercial").astype(int)
    d["month"] = pd.to_datetime(d.date).dt.month
    return d


def fit(X, y, seed=42):
    m = lgb.LGBMClassifier(random_state=seed, **PARAMS)
    m.fit(X[FEATS], y)
    return m


def report(name, y, p, labels):
    print(f"\n[{name}] n={len(y):,} accuracy={accuracy_score(y, p):.3f}")
    print(pd.DataFrame(confusion_matrix(y, p, labels=labels), index=[f"true_{l}" for l in labels],
                       columns=[f"pred_{l}" for l in labels]).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=Path, required=True)
    ap.add_argument("--rega", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-from", default="2026-01-01")
    a = ap.parse_args()

    d = pd.read_csv(a.deals, low_memory=False, parse_dates=["date"])
    d = features(d[d.clean & d.lat.notna()].copy())
    # training rows: drop fractional shares and junk (tiny areas or prices)
    ok = d.area.between(30, 20_000) & (d.price >= 50_000) & d.psqm.between(300, 30_000)
    lab = d[d.label.isin(["plot", "apartment", "built"]) & ok & (d.source == "moj")]

    # ---- validation 1: MOJ 2023 Q3 held out ----
    tr, te = lab[lab.quarter_id < 20233], lab[lab.quarter_id == 20233]
    mA = fit(tr, tr.label.eq("apartment"))
    pa = mA.predict_proba(te[FEATS])[:, 1]
    yt = te.label.where(te.label == "apartment", "not_apt")
    pt = np.where(pa >= 0.5, "apartment", "not_apt")
    report("MOJ 2023 Q3 (held out), apartment vs not", yt, pt, ["apartment", "not_apt"])
    rule = np.where(te.area < 250, "apartment", "not_apt")
    print(f"  v17 area rule (< 250 m2) on the same deeds: accuracy {accuracy_score(yt, rule):.3f}")
    conf = np.maximum(pa, 1 - pa)
    for thr in (0.6, 0.7, 0.8):
        k = conf >= thr
        print(f"  confident (p>={thr}): keeps {k.mean():.0%}, accuracy {accuracy_score(yt[k], pt[k]):.3f}")

    # ---- final model on all MOJ labels ----
    mA = fit(lab, lab.label.eq("apartment"))
    pa = mA.predict_proba(d[FEATS])[:, 1]
    d["p_apartment"] = pa
    d["p_built"] = 0.0
    d["p_plot"] = 1 - pa
    d["type_pred"] = np.where(pa >= 0.5, "apartment", "plot")
    # MOJ 2023 labels: apartments as given; its "plot" (villas hidden inside) stays plot
    keep_label = (d.source == "moj") & d.label.isin(["apartment", "plot"])
    d["type_final"] = np.where(keep_label, d.label, d.type_pred)
    d["type_conf"] = np.where(keep_label, 1.0, np.maximum(pa, 1 - pa))

    # ---- validation 3: shares vs REGA (MOJ 2024Q1-2025Q1) ----
    r = load_rega_sales(a.rega)
    r = r[r.label.isin(["plot", "apartment", "built"]) & (r.district_ar != "")]
    m = d[(d.source == "moj") & d.quarter_id.between(20241, 20251)]
    print("\n[Share check] MOJ predicted (expected counts) vs REGA deed counts, Riyadh city, 2024Q1-2025Q1")
    exp = m[["p_plot", "p_apartment", "p_built"]].sum().rename(lambda c: c[2:])
    hard = m.type_pred.value_counts()
    reg = r[r.quarter_id.between(20241, 20251)].groupby("label").n_deeds.sum()
    t = pd.DataFrame({"moj_expected": exp, "moj_hard": hard, "rega": reg})
    t = (t / t.sum()).round(3)
    print(t.to_string())
    print("  (MOJ has no built class: its plot share holds plots + villas, REGA splits them)")
    # district level: correlation of built share
    r["k"] = r.district_ar.map(norm)
    m = m.assign(k=m.district_ar.map(norm))
    rs = r[r.quarter_id.between(20241, 20251)].pivot_table(index="k", columns="label", values="n_deeds", aggfunc="sum").fillna(0)
    rs = rs.div(rs.sum(axis=1), axis=0)[rs.sum(axis=1) >= 50]
    ms = m.groupby("k")[["p_plot", "p_apartment", "p_built"]].mean().rename(columns=lambda c: c[2:])
    j = rs.join(ms, lsuffix="_rega", rsuffix="_moj", how="inner")
    for c in ("apartment",):
        mae = (j[f"{c}_rega"] - j[f"{c}_moj"]).abs().mean()
        print(f"  district {c} share: corr={j[f'{c}_rega'].corr(j[f'{c}_moj']):.2f}  mean abs gap={mae:.3f}  (n={len(j)} districts)")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.drop(columns=[c for c in FEATS if c not in ("lat", "lon", "n_props")]).to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"\nsaved {len(d):,} typed deals → {a.out}")
    print(d.groupby(["source"]).type_final.value_counts(normalize=True).round(3).unstack().to_string())


if __name__ == "__main__":
    main()
