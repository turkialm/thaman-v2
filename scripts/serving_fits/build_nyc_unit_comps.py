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
evidence level x borough x family from rolling 2026 residuals (tails 0.06; see the comment in main).

Writes data/processed/nyc_unit_comps.json (served by api/main.py for unit classes).

  python scripts/serving_fits/build_nyc_unit_comps.py
"""
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/nyc_unit_comps.json"
K = 0.5
MIN_AREA_N = 10
HIST_YEARS = 3
NEAR_K, NEAR_M = 10, 1000
TAIL = 0.09
ROLL = ROOT / "data/raw/dof_condo_units/dof_condo_units_2026.csv"   # DOF assessment roll (8y4t-faws), condo unit lots
SIZE_CLIP = 2.0
# residential units only (commercial condo units RB/RC/RK/RS/RP/RG/RH/... are not apartments)
COOP = {"D0", "D4", "C6", "C8"}
CONDO = {"R0", "R1", "R2", "R3", "R4", "R6", "R9", "RD", "RM", "RR"}


_ADDR_TOK = {"STREET": "ST", "AVENUE": "AVE", "AV": "AVE", "PLACE": "PL", "ROAD": "RD", "BOULEVARD": "BLVD",
             "DRIVE": "DR", "LANE": "LN", "PARKWAY": "PKWY", "TERRACE": "TER", "EAST": "E", "WEST": "W", "NORTH": "N",
             "SOUTH": "S", "COURT": "CT", "SQUARE": "SQ", "HIGHWAY": "HWY", "EXPRESSWAY": "EXPY"}


def norm_address(a) -> str:
    """Street address without unit, punctuation, ordinals or long-form words: '100 WEST 57TH STREET, 4B' and
    '100 W 57 ST' are one building (1,674 buildings were split across spellings; L-37)."""
    a = re.sub(r"\s+", " ", str(a).upper().split(",")[0]).strip()
    a = re.sub(r"\s+(APT|APARTMENT|UNIT|PH|STE|SUITE|FL|FLOOR)\.?\s*\S*.*$", "", a)
    a = re.sub(r"\s*#\s*\S+.*$", "", a)
    a = re.sub(r"\b(\d+)(ST|ND|RD|TH)\b", r"\1", a)
    a = a.replace(".", "")
    return " ".join(_ADDR_TOK.get(w, w) for w in a.split())


def fill_bin(d: pd.DataFrame) -> pd.DataFrame:
    """Sales from 2025 on carry no BIN (co-ops 0.1% vs 99.9% before), so one building was keyed by BIN for
    2022-24 and by address after: split in two, and 2025+ sales never saw the earlier history (L-38).
    Borrow the BIN of earlier sales of the same block + normalised address, else of the same lot (a co-op
    unit sale is on the building's lot). Building identity only, no prices: no look-ahead."""
    ok = d.bin.notna() & (d.bin % 1_000_000 != 0)
    if ok.all():
        return d
    na = d.address.map(norm_address)
    k = d[ok].assign(na=na[ok])
    mode = lambda s: s.mode().iloc[0]
    adr = k.groupby(["borough", "block", "na"]).bin.agg(mode)
    lot = k.groupby(["borough", "block", "lot"]).bin.agg(mode)
    m = d[~ok]
    fill = pd.Series([adr.get(x) for x in zip(m.borough, m.block, na[~ok])], index=m.index, dtype="float64")
    fill = fill.fillna(pd.Series([lot.get(x) for x in zip(m.borough, m.block, m.lot)], index=m.index, dtype="float64"))
    d = d.copy()
    d.loc[fill.dropna().index, "bin"] = fill.dropna()
    return d


def load():
    d = pd.read_csv(ROOT / "data/raw/sales_geocoded.csv", low_memory=False, parse_dates=["sale_date"])
    c = d.bldgclass.fillna("").str.upper().str[:2]
    d = d[c.isin(COOP | CONDO) & d.sale_price.between(50_000, 30_000_000)].copy()
    d["fam"] = np.where(d.bldgclass.str.upper().str[0] == "R", "condo", "coop")
    # bulk deeds: one price recorded on every unit of a multi-unit sale (e.g. 19 units at 308 W 30 St
    # each "sold" for the $3.8M total on 2026-07-31) -> not a unit price; drop when >= 3 units share it
    n_same = d.groupby(["borough", "block", "sale_date", "sale_price"]).sale_price.transform("size")
    d = d[n_same < 3].copy()
    d = fill_bin(d)
    ok = d.bin.notna() & (d.bin % 1_000_000 != 0)
    d["bkey"] = np.where(ok, d.bin.fillna(0).astype("int64").astype(str),
                         d.borough.astype(str) + "|" + d.block.astype(str) + "|" + d.address.map(norm_address))
    d["q"] = d.sale_date.dt.year * 4 + (d.sale_date.dt.month - 1) // 3
    d["lp"] = np.log(d.sale_price)
    # condo unit floor area (sales records have none): DOF roll by borough/block/lot; usq = log unit sq ft,
    # bmed = log median unit sq ft of the unit's condominium (condo_number)
    d["usq"], d["bmed"] = np.nan, np.nan
    if ROLL.exists():
        r = pd.read_csv(ROLL).sort_values("period").drop_duplicates(["boro", "block", "lot"], keep="last")
        # condo building = its condominium number (L-39): unit lots have no BIN from 2025 on, so 27% of 2025+
        # condo sales were address-keyed apart from their building's earlier BIN-keyed sales
        cn = r.rename(columns={"boro": "borough"})[["borough", "block", "lot", "condo_number"]].dropna()
        k = d[["borough", "block", "lot"]].merge(cn, on=["borough", "block", "lot"], how="left").condo_number.values
        m = (d.fam == "condo").values & pd.notna(k)
        d.loc[m, "bkey"] = ("C" + d.loc[m, "borough"].astype(str) + "|"
                            + pd.Series(k[m], index=d.index[m]).astype("int64").astype(str))
        r = r[(r.gross_sqft > 150) & (r.gross_sqft < 20000)]
        r["usq"] = np.log(r.gross_sqft)
        r["bmed"] = r.groupby("condo_number").usq.transform("median")
        d = d.drop(columns=["usq", "bmed"]).merge(r.rename(columns={"boro": "borough"})[["borough", "block", "lot", "usq", "bmed"]],
                                                  on=["borough", "block", "lot"], how="left")
        d.loc[d.fam != "condo", ["usq", "bmed"]] = np.nan
    return d


def fit(hist):
    """Index-adjust history to its last quarter; building / NTA / borough medians."""
    # quarters with < 50 sales are noise (condo sales nearly vanish from sales_geocoded after 2024:
    # 9,568 in 2024, 41 in 2025): carry the last solid quarter forward instead
    g = hist.groupby(["borough", "fam", "q"]).lp.agg(["median", "size"])
    g.loc[g["size"] < 50, "median"] = np.nan
    # a borough x family with no solid quarter at all (Staten Island co-ops) gets a flat index (0 shift)
    idx = g["median"].groupby(level=[0, 1]).transform(
        lambda s: s.ffill().bfill().rolling(3, min_periods=1, center=True).mean().fillna(0.0))
    last = idx.groupby(level=[0, 1]).last()
    h = hist.join(idx.rename("ix"), on=["borough", "fam", "q"]).join(last.rename("ixl"), on=["borough", "fam"])
    h["lpa"] = h.lp - h.ix + h.ixl
    h = h[h.sale_date >= h.sale_date.max() - pd.DateOffset(years=HIST_YEARS)]
    b = h.groupby("bkey").agg(n=("lpa", "size"), m=("lpa", "median"), fam=("fam", "first"), borough=("borough", "first"),
                              nta=("nta", "first"), lat=("latitude", "median"), lon=("longitude", "median"),
                              addr=("address", lambda x: x.str.split(",").str[0].str.strip().mode().iloc[0]),
                              last=("sale_date", "max"), msq=("bmed", "median"))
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


def estimate(t, b, nta, bor, pts, slope=0.0):
    t = t.join(b[["n", "m", "msq"]], on="bkey")
    t["n"] = t.n.fillna(0)
    near = near_median(pts, t)
    area = pd.Series([nta.get((a, f), np.nan) for a, f in zip(t.nta, t.fam)], index=t.index)
    area = area.fillna(pd.Series([bor.get((a, f), np.nan) for a, f in zip(t.borough, t.fam)], index=t.index))
    base = near.fillna(area)
    est = (t.n * t.m.fillna(0) + K * base) / (t.n + K)
    # condo unit size vs the building's median unit (only where the building is known, as in serving)
    if slope:
        x = (t.usq - t.msq).clip(-SIZE_CLIP, SIZE_CLIP)
        est = est + np.where((t.n > 0) & x.notna(), slope * x.fillna(0), 0.0)
    grp = np.where(t.n >= 3, "b3", np.where(t.n >= 1, "b1", np.where(near.notna(), "near", "area")))
    return est, pd.Series(grp, index=t.index)


def fit_size_slope(d):
    """Condo size elasticity, out of time: history < 2025 -> 2025 condo sales, Huber on the residual."""
    from sklearn.linear_model import HuberRegressor
    b, nta, bor, _, pts = fit(d[d.sale_date < "2025-01-01"])
    t = d[(d.sale_date >= "2025-01-01") & (d.sale_date < "2026-01-01") & (d.fam == "condo")]
    est, _ = estimate(t, b, nta, bor, pts)
    t = t.join(b[["n", "msq"]], on="bkey").assign(r=t.lp - est)
    t = t[(t.n > 0) & t.usq.notna() & t.msq.notna() & t.r.notna()]
    if len(t) < 500:
        return 0.0, len(t)
    x = (t.usq - t.msq).clip(-SIZE_CLIP, SIZE_CLIP).values.reshape(-1, 1)
    return round(float(HuberRegressor().fit(x, t.r).coef_[0]), 4), len(t)


def main():
    d = load()
    slope, n_slope = fit_size_slope(d)
    print(f"condo size elasticity {slope} (fit on {n_slope} 2025 condo sales in known buildings)")
    # 80% range: residual quantiles per evidence x borough x family. Residuals are rolling 2026 ones
    # (each quarter scored with only the history before it, as production is). Tail chosen on Q1->Q2
    # (first >= 80%: 0.09 -> 81.1%), confirmed on H2 (80.9%, median +/-62%). Before bulk deeds were
    # dropped and condo size used, 0.06 was needed for 79% at +/-84%.
    def rolled(hist_end, t0, t1):
        bb, nn, oo, _, pp = fit(d[d.sale_date < hist_end])
        tt = d[(d.sale_date >= t0) & (d.sale_date < t1)]
        e, g_ = estimate(tt, bb, nn, oo, pp, slope)
        ok_ = e.notna()
        return tt[ok_], (tt.lp - e)[ok_], g_[ok_]
    folds = [rolled("2026-01-01", "2026-01-01", "2026-04-01"), rolled("2026-04-01", "2026-04-01", "2026-07-01"),
             rolled("2026-07-01", "2026-07-01", "2027-01-01")]

    def quant(parts, tail=TAIL):
        tt = pd.concat([p_[0] for p_ in parts]); rr = pd.concat([p_[1] for p_ in parts]); gg = pd.concat([p_[2] for p_ in parts])
        kk = gg + "|" + tt.borough.astype(str) + "|" + tt.fam
        out = {}
        for k in kk.unique():
            x = rr[kk == k]
            x = x if len(x) >= 30 else rr[(gg == k.split("|")[0]) & (tt.fam == k.split("|")[2])]
            out[k] = [round(float(x.quantile(tail)), 4), round(float(x.quantile(1 - tail)), 4)]
        return out
    q1 = quant([folds[1]])                                   # calibrate on Q2 ...
    t, r, grp = folds[2]                                     # ... confirm on H2
    key = grp + "|" + t.borough.astype(str) + "|" + t.fam
    lo = key.map(lambda k: q1.get(k, [-0.7, 0.9])[0]); hi = key.map(lambda k: q1.get(k, [-0.7, 0.9])[1])
    h2cov = float(((lo <= r) & (r <= hi)).mean())
    halfw = float(np.median((np.exp(hi) - np.exp(lo)) / 2))
    q = quant(folds)
    # accuracy check: history < 2026 -> all 2026 unit sales
    b, nta, bor, _, pts = fit(d[d.sale_date < "2026-01-01"])
    t = d[d.sale_date >= "2026-01-01"]
    est, grp = estimate(t, b, nta, bor, pts, slope)
    ok = est.notna()
    t, est, grp = t[ok], est[ok], grp[ok]
    r = t.lp - est
    g = grp
    ape = np.abs(np.exp(-r) - 1)
    check = {"test": "history < 2026 -> 2026 unit sales", "n": int(ok.sum()), "covers_pct": round(float(ok.mean() * 100), 1),
             "medape_pct": round(float(ape.median() * 100), 2), "bias_pct": round(float(np.expm1(np.median(-r)) * 100), 1),
             "range_coverage_h2_pct": round(h2cov * 100, 1),
             "range_median_halfwidth_pct": round(halfw * 100, 1), "range_tail": TAIL,
             "medape_by_evidence": {k: round(float(ape[g == k].median() * 100), 1) for k in ("b3", "b1", "near", "area") if (g == k).any()},
             "medape_by_family": {k: round(float(v * 100), 1) for k, v in ape.groupby(t.fam).median().items()},
             "n_by_family": {k: int(v) for k, v in t.fam.value_counts().items()},
             "medape_by_borough": {int(k): round(float(v * 100), 1) for k, v in ape.groupby(t.borough).median().items()}}
    print(json.dumps(check, indent=1))
    # production table: all history
    b, nta, bor, lastq, pts = fit(d)
    doc = {"built": date.today().isoformat(), "k": K,
           "condo_size": {"slope": slope, "clip": SIZE_CLIP, "fit_n": n_slope,
                          "note": "log price += slope * clip(log(unit sqft / building median unit sqft)); condos in known buildings"}, "asof_quarter": f"{lastq // 4} Q{lastq % 4 + 1}",
           "interval_q10_q90": q, "check": check,
           "buildings": [[k, round(r.lat, 6), round(r.lon, 6), r.fam, int(r.borough), r.nta, int(r.n), round(r.m, 4), r.addr,
                          round(float(np.exp(r.msq))) if pd.notna(r.msq) else None]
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
