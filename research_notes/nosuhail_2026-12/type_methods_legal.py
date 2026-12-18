"""Valuation methods by property type, legal data only (MOJ open deeds + REGA open indicators + GHSL).

Rerun of the data plan's type_methods.py (2026-12-17, v14 data) with every non-legal input replaced:
  cells     the no-Suhail run's own table (ns_NSb_s42/df.pkl: REGA district cells to 2025 Q3 + MOJ 2025 Q4 / 2026 cells)
            instead of the R0 table (which carried Suhail cells)
  deals     MOJ open deed files 2020 Q1 - 2026 Q2 read directly (Riyadh, residential, one property, 300-60k SAR/m2);
            type = MOJ's own type where the file has one, else area rule (< 250 m2 apartment, else plot_or_villa).
            The old s8_deals table (MOJ + Suhail, Suhail-trained labeller, Suhail cross-dedupe) is not used.
  age       district building age = 2025 - GHSL mean built year (CC BY 4.0) instead of SA_Aqar listing age
  base      no-Suhail NSb seeds (same seed) instead of R0; v16 live for reference
Methods (unchanged formulas, see TYPE_METHODS.md): apartments = district standard price x unit size factor;
plots = standard price x size factor, >= 5,000 m2 own segment; villas = market factor x (land + depreciated building).
Checks: Gate 1 legal (MOJ 2026 cells, NSb holdout), Gate 2 (MOJ deeds 2025 Q3 - 2026 Q1) and Q2-2026 point in time
(score_pit.py output; types by area rule, so villas cannot be told from plots there), REGA villa check (90 districts).
TM_INDEX=1 moves old cells to the last quarter with a city index (default 0).
  python type_methods_legal.py
"""
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
APP = Path.home() / "Desktop/THAMAN/thaman-app"
sys.path.insert(0, str(APP))
from api.riyadh_market import norm_district as norm  # noqa: E402

C = WT / "models/candidates"
MOJ_DIR = APP / "data/new_data_2026-12-09/riyadh/moj_sales_official"
SEEDS = [42, 7, 2026, 1, 2, 3]
T = {"apartment": "شقة", "plot": "قطعة أرض-سكنى", "villa": "فيلا"}
LARGE, VILLA_LAND = 5000, 400
USE_INDEX = os.environ.get("TM_INDEX", "0") == "1"


def qshift(q, k):
    y, s = divmod(q, 10)
    i = y * 4 + s - 1 - k
    return (i // 4) * 10 + i % 4 + 1


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def load_moj():
    parts = []
    for f in sorted(MOJ_DIR.glob("moj_sales_20*_Q*.csv")):
        y, qn = re.findall(r"(\d{4})_Q(\d)", f.name)[0]
        d = pd.read_csv(f, encoding="utf-8-sig", dtype=str, low_memory=False)
        d.columns = d.columns.str.strip()
        dist = d["الحي"] if "الحي" in d else d["المدينة / الحي"].str.split("/", n=1).str[-1]
        price = d["السعر بالريال السعودي"] if "السعر بالريال السعودي" in d else d["السعر"]
        typ = d["نوع العقار"].str.strip() if "نوع العقار" in d else pd.Series(np.nan, index=d.index)
        parts.append(pd.DataFrame({"city": d["المدينة"].str.strip(), "district_raw": dist.str.strip(),
                                   "class_ar": d["تصنيف العقار"].str.strip(), "n_props": num(d["عدد العقارات"]),
                                   "price": num(price), "area": num(d["المساحة"]), "type_ar": typ,
                                   "quarter_id": int(y) * 10 + int(qn)}))
    m = pd.concat(parts, ignore_index=True)
    m = m[(m.city == "الرياض") & (m.class_ar == "سكني") & (m.n_props == 1) & (m.price >= 50_000) & (m.area >= 20)]
    m["psqm"] = m.price / m.area
    m = m[m.psqm.between(300, 60_000)].copy()
    real = m.type_ar.map({"شقة": "apartment", "قطعة أرض": "plot", "فيلا": "villa", "بيت": "villa"})
    m["type"] = real.fillna(pd.Series(np.where(m.area < 250, "apartment", "plot_or_villa"), index=m.index))
    m.loc[m.type_ar.notna() & real.isna(), "type"] = "other"
    m["type_cell"] = m.type.map({"apartment": T["apartment"], "plot": T["plot"], "plot_or_villa": T["plot"]})
    m["d"] = m.district_raw.map(norm)
    m["lp"], m["la"] = np.log(m.psqm), np.log(m.area)
    return m


def district_age():
    """2025 - GHSL mean built year per Riyadh polygon (built in the Jeddah v7 study's way)."""
    sys.path.insert(0, str(Path.home() / "Desktop/THAMAN/thaman-dataplan-wt/research_notes/city_expansion/jeddah/prototype"))
    import jeddah_model_v7 as J7
    from shapely.geometry import shape
    from shapely.ops import unary_union
    gj = json.loads((APP / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
    polys = {}
    for ft in gj["features"]:
        if ft["properties"].get("name_ar"):
            k = norm(ft["properties"]["name_ar"])
            g = shape(ft["geometry"])
            polys[k] = unary_union([polys[k], g]) if k in polys else g
    tifs = {e: sorted((J7.RAW / "ghsl/ruh_tif").glob(f"GHS_BUILT_S_E{e}_*.tif")) for e in J7.EPOCHS}
    yr = J7.ghsl_year(polys, tifs)
    return {k: 2025 - v for k, v in yr.items() if np.isfinite(v)}


cells = pd.read_pickle(C / "ns_NSb_s42/df.pkl")[["district_ar", "quarter_id", "typecategoryar", "deed_counts", "sale_price_sar_sqm"]]
cells["d"] = cells.district_ar.map(norm)
cells["lp"] = np.log(cells.sale_price_sar_sqm)
deals = load_moj()
AGE = district_age()
AGE_MED = float(np.median(list(AGE.values())))


@lru_cache(None)
def city_index(t):
    c = cells[cells.typecategoryar == T[t]]
    qs = sorted(c.quarter_id.unique())
    idx, v = {qs[0]: 0.0}, 0.0
    for a, b in zip(qs, qs[1:]):
        j = c[c.quarter_id == b].set_index("d").join(c[c.quarter_id == a].set_index("d").lp.rename("lp0"), how="inner")
        if len(j) >= 3:
            diff, w = (j.lp - j.lp0).to_numpy(), j.deed_counts.to_numpy()
            o = np.argsort(diff)
            v += float(diff[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])
        idx[b] = v
    return idx


@lru_cache(None)
def std_price(t, d, q):
    c = cells[(cells.typecategoryar == T[t]) & (cells.d == d) & (cells.quarter_id < q)]
    for k in (4, 8):
        x = c[c.quarter_id >= qshift(q, k)]
        if len(x):
            adj = x.lp
            if USE_INDEX:
                idx = city_index(t)
                ref = idx.get(qshift(q, 1), max(v for qq, v in idx.items() if qq < q))
                adj = x.lp + ref - x.quarter_id.map(idx)
            return float(np.average(adj, weights=x.deed_counts))
    return None


@lru_cache(None)
def size_fit(t, q):
    lo, hi = {"apartment": (40, 400), "plot": (150, LARGE)}[t]
    x = deals[(deals.type_cell == T[t]) & (deals.quarter_id < q) & (deals.quarter_id >= qshift(q, 8)) & deals.area.between(lo, hi)]
    g = x.groupby(["d", "quarter_id"])
    xa, xp = x.la - g.la.transform("mean"), x.lp - g.lp.transform("mean")
    b = float((xa * xp).sum() / (xa ** 2).sum()) if len(x) > 50 else 0.0
    md = x.groupby("d").area.agg(["median", "size"])
    return b, md.loc[md["size"] >= 5, "median"].to_dict(), float(x.area.median()) if len(x) else np.nan


def size_factor(t, d, q, area):
    lo, hi = {"apartment": (40, 400), "plot": (150, LARGE)}[t]
    b, md, city = size_fit(t, q)
    a_d = md.get(d, city)
    if area is None or not np.isfinite(a_d):
        return 0.0
    return b * (np.log(np.clip(area, lo, hi - 1)) - np.log(a_d))


@lru_cache(None)
def large_L(q):
    x = deals[(deals.type_cell == T["plot"]) & (deals.quarter_id < q) & (deals.quarter_id >= qshift(q, 8)) & (deals.area >= LARGE)]
    r = [lp - s for lp, d, qq in zip(x.lp, x.d, x.quarter_id) if (s := std_price("plot", d, qq)) is not None]
    return float(np.median(r)) if len(r) >= 10 else 0.0, len(r)


def land(d, q, area):
    s = std_price("plot", d, q)
    if s is None:
        return None
    if area is not None and area >= LARGE:
        return s + large_L(q)[0]
    return s + size_factor("plot", d, q, area)


def dep(d):
    return max(1 - 0.02 * AGE.get(d, AGE_MED), 0.4)


@lru_cache(None)
def villa_fit(q):
    v = cells[(cells.typecategoryar == T["villa"]) & (cells.quarter_id < q) & (cells.quarter_id >= qshift(q, 8))]
    rows = [(qq, p, np.exp(lv), dep(d)) for d, qq, p in zip(v.d, v.quarter_id, v.sale_price_sar_sqm)
            if (lv := land(d, qq, VILLA_LAND)) is not None]
    r = pd.DataFrame(rows, columns=["q", "p", "land", "dep"])
    k = float(np.median((r.p - r.land) / r.dep))
    recent = r[r.q >= qshift(q, 4)]
    recent = recent if len(recent) >= 10 else r
    return k, float(np.median(recent.p / (recent.land + k * recent.dep))), len(r)


def predict(t, d, q, area):
    if t == "apartment":
        s = std_price("apartment", d, q)
        return None if s is None else float(np.exp(s + size_factor("apartment", d, q, area)))
    if t in ("plot", "plot_or_villa"):
        lv = land(d, q, area)
        return None if lv is None else float(np.exp(lv))
    if t == "villa":
        lv = land(d, q, area)
        if lv is None:
            return None
        k, m, _ = villa_fit(q)
        return float(m * (np.exp(lv) + k * dep(d)))


def medape(p, a):
    return float(100 * np.median(np.abs(np.asarray(p, float) / np.asarray(a, float) - 1)))


def deed_check(path, label):
    p = pd.read_csv(path, encoding="utf-8-sig")
    p["d"] = p.api_district.fillna(p.district_ar).map(norm)
    p["m"] = [predict(t, d, q, a) for t, d, q, a in zip(p.type, p.d, p.q, p.area_sqm)]
    rows = []
    for seg in ("apartment", "plot_or_villa", "all"):
        x = p if seg == "all" else p[p.type == seg]
        ok = x.m.notna() & (x.type == seg if seg != "all" else True)
        base = [medape(x[f"raw_NSb_s{s}"], x.psqm) for s in SEEDS]
        hyb = [medape(np.where(ok, x.m, x[f"raw_NSb_s{s}"]), x.psqm) for s in SEEDS]
        diff = np.subtract(hyb, base)
        rows.append({"check": label, "segment": seg, "n": len(x), "coverage": round(float(x.m.notna().mean()), 3),
                     "v16_served": medape(x.served_v16, x.psqm), "no_suhail": np.mean(base), "method": np.mean(hyb),
                     "diff": f"{diff.mean():+.2f}±{diff.std(ddof=1):.2f}", "seeds_better": int((diff < 0).sum()),
                     "method_only_on_covered": medape(x.m[x.m.notna()], x.psqm[x.m.notna()])})
    return rows


def gate1():
    hs = {}
    for s in SEEDS:
        h = pd.read_csv(C / f"ns_NSb_s{s}/holdout_preds_riyadh.csv", encoding="utf-8-sig")
        h["d"] = h.district_ar.map(norm)
        h["seg"] = np.select([h.is_apartment == 1, h.is_residential_plot == 1], ["apartment", "plot"], "other")
        h["m"] = [predict(t, d, q, None) if t != "other" else None for t, d, q in zip(h.seg, h.d, h.quarter_id)]
        hs[s] = h
    live = json.load(open(C / "ns_NSb_s42/comparison.json"))
    lv = {"all": live["live_same_rows"]["medape"], "apartment": live["live_by_type"]["apartment"]["medape"],
          "plot": live["live_by_type"]["residential_plot"]["medape"]}
    rows = []
    for seg in ("apartment", "plot", "all"):
        base, hyb = [], []
        for h in hs.values():
            x = h if seg == "all" else h[h.seg == seg]
            ok = x.m.notna()
            base.append(medape(x.y_pred_psqm, x.y_true_psqm))
            hyb.append(medape(np.where(ok, x.m, x.y_pred_psqm), x.y_true_psqm))
        diff = np.subtract(hyb, base)
        rows.append({"check": "G1 legal", "segment": seg, "n": len(x), "coverage": round(float(x.m.notna().mean()), 3),
                     "v16_served": lv[seg], "no_suhail": np.mean(base), "method": np.mean(hyb),
                     "diff": f"{diff.mean():+.2f}±{diff.std(ddof=1):.2f}", "seeds_better": int((diff < 0).sum())})
    return rows


def villa_check():
    reg = []
    for f in sorted((APP / "data/new_data_2026-12-09/riyadh/rega_riyadh").glob("Sales_transaction_indicators_in_Riyadh_*2025.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        cols = list(d.columns)
        d = d.rename(columns={cols[4]: "city", cols[5]: "district", cols[6]: "ptype", cols[8]: "n", cols[9]: "value", cols[10]: "area"})
        reg.append(d[(d.city == "الرياض") & (d.ptype == "فيلا")][["district", "n", "value", "area"]])
    reg = pd.concat(reg)
    for c in ("n", "value", "area"):
        reg[c] = pd.to_numeric(reg[c], errors="coerce")
    a = reg.groupby("district").sum().reset_index()
    gj = json.loads((APP / "data/processed/riyadh_district_polygons.geojson").read_text(encoding="utf-8"))
    names = {norm(f["properties"]["name_ar"]) for f in gj["features"] if f["properties"].get("name_ar")}
    a["d"] = a.district.map(norm)
    a = a[a.d.isin(names) & (a.n >= 5)].copy()
    a["actual"] = a.value / a.area
    a["m"] = [predict("villa", d, 20264, float(np.clip(ar / n, 250, 1200))) for d, ar, n in zip(a.d, a.area, a.n)]
    x = a.dropna(subset=["m"])
    base = {}
    for line in open(HERE / "villa.txt"):
        g = re.match(r"(\S+?)(?:_s(\d+))?\s+n=\d+ .*MedAPE ([\d.]+)", line)
        if g:
            base.setdefault(g[1], []).append(float(g[3]))
    return {"n_rega": len(a), "n_method": len(x), "method": round(medape(x.m, x.actual), 2),
            "pred_over_actual": round(float(np.exp(np.median(np.log(x.m / x.actual)))), 3),
            "v16": base["v16"][0], "no_suhail_NSb": round(float(np.mean(base["NSb"])), 2)}


def main():
    pd.set_option("display.width", 250)
    log = {"deals_by_type": deals.type.value_counts().to_dict(),
           "typed_quarters": sorted(int(q) for q in deals[deals.type_ar.notna()].quarter_id.unique()),
           "age_districts": len(AGE), "age_median": round(AGE_MED, 1)}
    rows = gate1() + deed_check(HERE / "gate2_pit.csv", "G2") + deed_check(HERE / "q2_pit.csv", "Q2")
    o = pd.DataFrame(rows).round(2)
    v = villa_check()
    tag = f"idx{int(USE_INDEX)}"
    o.to_csv(HERE / f"type_methods_{tag}.csv", index=False, encoding="utf-8-sig")
    log["villa_check"] = v
    log["fits"] = {q: {"apt_b": round(size_fit("apartment", q)[0], 3), "plot_b": round(size_fit("plot", q)[0], 3),
                       "large_L": np.round(large_L(q), 3).tolist(), "villa_k_m_n": np.round(villa_fit(q), 3).tolist()}
                   for q in (20253, 20261, 20262, 20264)}
    json.dump(log, open(HERE / f"type_methods_{tag}.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(o.to_string(index=False))
    print(json.dumps(log, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
