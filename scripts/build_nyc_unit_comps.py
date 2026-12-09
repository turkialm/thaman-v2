"""
build_nyc_unit_comps.py
=======================
Same-building comparables for NYC co-op / condo apartments (co-op D0 D4 C6 C8; residential condo
R0-R4 R6 R9 RD RM RR).

The frozen v22 model learned these classes against the WHOLE building's area and unit count, so it
cannot price one apartment (+87% bias on 2026 unit sales). The sales file has every unit sale with
its building (BIN) but no unit floor area. So an apartment is priced from its own building's recent
unit sales, adjusted to the latest quarter with a borough x {co-op, condo} price index, and shrunk
toward the local market when the building has few sales:

    log price = (n_b * m_b + k * m_near) / (n_b + k),  k = 0.5
    m_near = median of the 10 nearest same-family unit sales within 1 km (fallback NTA, then borough)

Backtest (history < 2026 -> 10,409 unit sales in 2026): covers 100%, MedAPE ~26%, bias ~-1%
(the nearest-sales term beat the NTA median: 30.6% -> 25.6% overall, Manhattan 38.2% -> 31.8%). The 80% range = residual 10/90% quantiles per
evidence level x borough, fitted on 2026 H1 and checked on 2026 H2.

Writes data/processed/nyc_unit_comps.json (served by api/main.py for unit classes).

  python scripts/build_nyc_unit_comps.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed/nyc_unit_comps.json"
K = 0.5
MIN_AREA_N = 10
HIST_YEARS = 3
NEAR_K, NEAR_M = 10, 1000
# residential units only (commercial condo units RB/RC/RK/RS/RP/RG/RH/... are not apartments)
COOP = {"D0", "D4", "C6", "C8"}
CONDO = {"R0", "R1", "R2", "R3", "R4", "R6", "R9", "RD", "RM", "RR"}


def load():
    d = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"])
    c = d.bldgclass.fillna("").str.upper().str[:2]
    d = d[c.isin(COOP | CONDO) & d.sale_price.between(50_000, 30_000_000)].copy()
    d["fam"] = np.where(d.bldgclass.str.upper().str[0] == "R", "condo", "coop")
    ok = d.bin.notna() & (d.bin % 1_000_000 != 0)
    d["bkey"] = np.where(ok, d.bin.fillna(0).astype("int64").astype(str),
                         d.borough.astype(str) + "|" + d.block.astype(str) + "|" + d.address.str.split(",").str[0].str.strip())
    d["q"] = d.sale_date.dt.year * 4 + (d.sale_date.dt.month - 1) // 3
    d["lp"] = np.log(d.sale_price)
    return d


def fit(hist):
    """Index-adjust history to its last quarter; building / NTA / borough medians."""
    # quarters with < 50 sales are noise (condo sales nearly vanish from sales_geocoded after 2024:
    # 9,568 in 2024, 41 in 2025): carry the last solid quarter forward instead
    g = hist.groupby(["borough", "fam", "q"]).lp.agg(["median", "size"])
    g.loc[g["size"] < 50, "median"] = np.nan
    idx = g["median"].groupby(level=[0, 1]).transform(lambda s: s.ffill().rolling(3, min_periods=1, center=True).mean())
    last = idx.groupby(level=[0, 1]).last()
    h = hist.join(idx.rename("ix"), on=["borough", "fam", "q"]).join(last.rename("ixl"), on=["borough", "fam"])
    h["lpa"] = h.lp - h.ix + h.ixl
    h = h[h.sale_date >= h.sale_date.max() - pd.DateOffset(years=HIST_YEARS)]
    b = h.groupby("bkey").agg(n=("lpa", "size"), m=("lpa", "median"), fam=("fam", "first"), borough=("borough", "first"),
                              nta=("nta", "first"), lat=("latitude", "median"), lon=("longitude", "median"),
                              addr=("address", lambda x: x.str.split(",").str[0].str.strip().mode().iloc[0]),
                              last=("sale_date", "max"))
    nta = h.groupby(["nta", "fam"]).lpa.agg(["median", "size"])
    nta = nta[nta["size"] >= MIN_AREA_N]["median"]
    bor = h.groupby(["borough", "fam"]).lpa.median()
    pts = h[h.latitude.notna()][["latitude", "longitude", "fam", "lpa"]]
    return b, nta, bor, int(hist.q.max()), pts


def near_median(pts, t):
    out = pd.Series(np.nan, index=t.index)
    for fam in ("coop", "condo"):
        p, q = pts[pts.fam == fam], t[(t.fam == fam) & t.latitude.notna()]
        if len(p) < NEAR_K or not len(q):
            continue
        dist, ii = cKDTree(np.c_[p.latitude, p.longitude * 0.76]).query(np.c_[q.latitude, q.longitude * 0.76], k=NEAR_K)
        v = np.where(dist * 111_000 < NEAR_M, p.lpa.values[ii], np.nan)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            out.loc[q.index] = np.nanmedian(v, axis=1)
    return out


def estimate(t, b, nta, bor, pts):
    t = t.join(b[["n", "m"]], on="bkey")
    t["n"] = t.n.fillna(0)
    near = near_median(pts, t)
    area = pd.Series([nta.get((a, f), np.nan) for a, f in zip(t.nta, t.fam)], index=t.index)
    area = area.fillna(pd.Series([bor.get((a, f), np.nan) for a, f in zip(t.borough, t.fam)], index=t.index))
    base = near.fillna(area)
    est = (t.n * t.m.fillna(0) + K * base) / (t.n + K)
    grp = np.where(t.n >= 3, "b3", np.where(t.n >= 1, "b1", np.where(near.notna(), "near", "area")))
    return est, pd.Series(grp, index=t.index)


def main():
    d = load()
    # 80% range: residual 10/90% quantiles per evidence level x borough (history < 2026). Fitted on
    # 2026 H1 sales, checked on H2; the production table then uses all 2026 residuals.
    b, nta, bor, _, pts = fit(d[d.sale_date < "2026-01-01"])
    t = d[d.sale_date >= "2026-01-01"]
    est, grp = estimate(t, b, nta, bor, pts)
    ok = est.notna()
    t, est, grp = t[ok], est[ok], grp[ok]
    r = t.lp - est
    key = grp + "|" + t.borough.astype(str)

    def quant(mask):
        out = {}
        for k in key[mask].unique():
            rr = r[mask & (key == k)]
            rr = rr if len(rr) >= 30 else r[mask & (grp == k.split("|")[0])]
            out[k] = [round(float(rr.quantile(0.1)), 4), round(float(rr.quantile(0.9)), 4)]
        return out
    h1 = t.sale_date < "2026-07-01"
    q1 = quant(h1)
    lo = key[~h1].map(lambda k: q1.get(k, [-0.6, 0.8])[0]); hi = key[~h1].map(lambda k: q1.get(k, [-0.6, 0.8])[1])
    h2cov = float(((lo <= r[~h1]) & (r[~h1] <= hi)).mean())
    q = quant(pd.Series(True, index=t.index))
    lo = key.map(lambda k: q[k][0]); hi = key.map(lambda k: q[k][1])
    g = grp
    ape = np.abs(np.exp(-r) - 1)
    check = {"test": "history < 2026 -> 2026 unit sales", "n": int(ok.sum()), "covers_pct": round(float(len(t) / len(d[d.sale_date >= "2026-01-01"]) * 100), 1),
             "medape_pct": round(float(ape.median() * 100), 2), "bias_pct": round(float(np.expm1(np.median(-r)) * 100), 1),
             "range_coverage_h2_pct": round(h2cov * 100, 1),
             "range_median_halfwidth_pct": round(float(np.median((np.exp(hi) - np.exp(lo)) / 2) * 100), 1),
             "medape_by_evidence": {k: round(float(ape[g == k].median() * 100), 1) for k in ("b3", "b1", "near", "area") if (g == k).any()},
             "medape_by_family": {k: round(float(v * 100), 1) for k, v in ape.groupby(t.fam).median().items()},
             "n_by_family": {k: int(v) for k, v in t.fam.value_counts().items()},
             "medape_by_borough": {int(k): round(float(v * 100), 1) for k, v in ape.groupby(t.borough).median().items()}}
    print(json.dumps(check, indent=1))
    # production table: all history
    b, nta, bor, lastq, pts = fit(d)
    doc = {"built": date.today().isoformat(), "k": K, "asof_quarter": f"{lastq // 4} Q{lastq % 4 + 1}",
           "interval_q10_q90": q, "check": check,
           "buildings": [[k, round(r.lat, 6), round(r.lon, 6), r.fam, int(r.borough), r.nta, int(r.n), round(r.m, 4), r.addr]
                         for k, r in b.iterrows() if pd.notna(r.lat)],
           "nta_fam": {f"{a}|{f}": round(float(v), 4) for (a, f), v in nta.items()},
           "borough_fam": {f"{a}|{f}": round(float(v), 4) for (a, f), v in bor.items()},
           "near": {"k": NEAR_K, "max_m": NEAR_M,
                    "sales": [[round(r.latitude, 5), round(r.longitude, 5), r.fam, round(r.lpa, 3)] for r in pts.itertuples()]}}
    OUT.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(doc['buildings']):,} buildings, {len(doc['nta_fam'])} NTA groups, "
          f"{OUT.stat().st_size // 1024} KB, as of {doc['asof_quarter']}")


if __name__ == "__main__":
    main()
