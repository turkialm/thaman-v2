"""
Accuracy and honesty scoreboard, both cities, strictly out of time.

    python scripts/monitoring/scoreboard.py [--split 2026-07-01] [--riyadh-split 2026-04-01] [--json out.json]

Everything served after training is re-fitted here on sales BEFORE --split and scored on sales
on/after it, so no number below has seen its own test sales:
  NYC buildings  raw v22 serving scores (nyc_oot_2026_preds_raw.csv) -> borough×class calibration
                 (fit_nyc_market_calibration.offsets) and Mondrian ranges (borough × price tier,
                 recency-weighted, as served) fitted on the early months.
  Riyadh deeds   MOJ open-data sale deeds, POINT-IN-TIME v17 scores (riyadh_moj_pit_preds_raw.csv: lag maps
                 from earlier quarters only, ledger L-19) -> size adjustment and ranges per type × SAR/m²
                 tier fitted on the early months; bulk batches once + IAAO trim (fit_conformal_riyadh.market_deals).
                 MOJ stops carrying Riyadh city after 2026 Q2, so Riyadh uses its own split (--riyadh-split,
                 default 2026-04-01) and only 2026 deeds (2025 Q3-Q4 cells are in v17's training).
Reports MedAPE, R² (log), IAAO median ratio / COD / PRD, and 80% range coverage, overall and per
segment. IAAO targets: median ratio 0.90–1.10, PRD 0.98–1.03; coverage target 78–82%.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "serving_fits"))
from models.conformal import fit_mondrian  # noqa: E402

ALPHA, RHO, K = 0.2, 0.85, 10.0


def metrics(y, p, inside=None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = p / y
    med = float(np.median(r))
    ly, lp = np.log(y), np.log(p)
    out = {"n": int(len(y)), "medape": round(float(np.median(np.abs(r - 1)) * 100), 2),
           "r2_log": round(float(1 - ((ly - lp) ** 2).sum() / ((ly - ly.mean()) ** 2).sum()), 4),
           "median_ratio": round(med, 3), "cod": round(float(100 * np.mean(np.abs(r - med)) / med), 1),
           "prd": round(float(np.mean(r) / (p.sum() / y.sum())), 3)}
    if inside is not None:
        out["coverage"] = round(float(np.mean(inside)) * 100, 1)
    return out


def table(df, seg, y, p, inside):
    rows = {"ALL": metrics(df[y], df[p], df[inside])}
    for k, g in df.groupby(seg):
        if len(g) >= 20:
            rows[str(k)] = metrics(g[y], g[p], g[inside])
    return rows


def ranges(cal, test, group_col, fallback):
    t = fit_mondrian(cal.score, cal[group_col], cal.age, ALPHA, RHO, fallback=fallback)
    look = lambda g: next(t[k] for k in (g, fallback(g), "__all__") if k in t and np.isfinite(t[k]))  # noqa: E731
    return test.score <= test[group_col].map(look)


def nyc(split):
    import fit_nyc_market_calibration as C
    p = pd.read_csv(ROOT / "data/processed/nyc_oot_2026_preds_raw.csv", parse_dates=["sale_date"])
    s = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"],
                    usecols=["sale_date", "sale_price", "bldgclass", "borough", "apartment_number", "address"])
    m = p.merge(s.drop_duplicates(["sale_date", "sale_price", "bldgclass", "borough"]),
                on=["sale_date", "sale_price", "bldgclass", "borough"], how="left")
    m = m[~(m.apartment_number.notna() | m.address.str.contains(",", na=False))].copy()   # buildings only
    m["r"] = np.log(m.sale_price / m.pred)
    cal, test = m[m.sale_date < split].copy(), m[m.sale_date >= split].copy()
    off = C.offsets(cal, K)
    for d in (cal, test):
        d["cal"] = d.pred * np.exp(C.keys(d).map(off).fillna(0.0))
        d["score"] = np.abs(np.log(d.sale_price / d.cal))
        d["tier"] = pd.cut(d.cal, [0, 750_000, 1_500_000, 3_000_000, np.inf],
                           labels=["lt750k", "750k-1.5m", "1.5m-3m", "gt3m"], right=False).astype(str)
        d["group"] = d.borough.astype(str) + "|" + d.tier
        d["age"] = d.sale_date.dt.year * 12 + d.sale_date.dt.month
        d["family"] = d.bldgclass.str[0]
        d["boro"] = d.borough.map({1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"})
    test["inside"] = ranges(cal, test, "group", lambda g: g.split("|")[0])
    return {"fit": f"{len(cal)} sales < {split}", "test": f"{len(test)} sales >= {split}",
            "raw_model": metrics(test.sale_price, test.pred),
            "by_borough": table(test, "boro", "sale_price", "cal", "inside"),
            "by_tier": table(test, "tier", "sale_price", "cal", "inside"),
            "by_class_family": table(test, "family", "sale_price", "cal", "inside")}


def riyadh(split):
    import fit_riyadh_size_adjustment as A
    sys.path.insert(0, str(ROOT / "scripts" / "monitoring"))
    from backtest import riyadh_data
    from fit_conformal_riyadh import disp_cuts, disp_groups, fit_ranges
    from backtest import read_pit
    raw = read_pit()
    raw = raw[raw.q >= A.FIT_FROM]                            # deeds v17 never trained on
    p = riyadh_data()                                         # point-in-time scores, bulk once, non-market trim
    p = p[p.q >= A.FIT_FROM]
    p["pred_psqm"] = A.apply(p, A.fit(raw[raw.date < split]))  # size adjustment as served (all deals), before the split
    p["score"] = np.abs(np.log(p.psqm / p.pred_psqm))
    p["tier"] = pd.cut(p.pred_psqm, [0, 3000, 6000, np.inf], labels=["lt3k", "3k-6k", "gt6k"], right=False).astype(str)
    cal, test = p[p.date < split].copy(), p[p.date >= split].copy()
    cuts = disp_cuts(cal)                                     # served groups (L-46), cut points before the split
    cal["group"], test["group"] = disp_groups(cal, cuts), disp_groups(test, cuts)
    t = fit_ranges(cal.score, cal.group, cal.age, ALPHA, RHO)
    test["inside"] = test.score <= test.group.map(
        lambda g: next(t[k] for k in (g, g.split("|")[0], "__all__") if k in t and np.isfinite(t[k])))
    return {"fit": f"{len(cal)} deeds < {split}", "test": f"{len(test)} deeds >= {split}",
            "by_type": table(test, "ptype", "psqm", "pred_psqm", "inside"),
            "by_tier": table(test, "tier", "psqm", "pred_psqm", "inside")}


def show(title, rows):
    print(f"\n{title}")
    print(f"  {'segment':16}{'n':>6}{'MedAPE':>8}{'R²log':>8}{'ratio':>7}{'COD':>6}{'PRD':>7}{'cover':>7}")
    for k, v in rows.items():
        print(f"  {k:16}{v['n']:>6}{v['medape']:>7.1f}%{v['r2_log']:>8.3f}{v['median_ratio']:>7.2f}"
              f"{v['cod']:>6.1f}{v['prd']:>7.3f}{v.get('coverage', float('nan')):>6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="2026-07-01")
    ap.add_argument("--riyadh-split", default="2026-04-01")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {"split": a.split, "nyc_buildings": nyc(a.split), "riyadh_split": a.riyadh_split, "riyadh_deals": riyadh(a.riyadh_split)}
    n, r = out["nyc_buildings"], out["riyadh_deals"]
    print(f"NYC buildings: calibration + ranges fit on {n['fit']}, scored on {n['test']}")
    print(f"  raw model before calibration: {n['raw_model']}")
    show("NYC by borough", n["by_borough"])
    show("NYC by price tier", n["by_tier"])
    show("NYC by class family", n["by_class_family"])
    print(f"\nRiyadh deals: ranges fit on {r['fit']}, scored on {r['test']}")
    show("Riyadh by type", r["by_type"])
    show("Riyadh by SAR/m² tier", r["by_tier"])
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
