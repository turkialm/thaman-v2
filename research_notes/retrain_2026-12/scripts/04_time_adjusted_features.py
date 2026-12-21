"""
04_time_adjusted_features.py: the "district price moved forward in time" feature table, point-in-time.

For every (district, model ptype, quarter q) it uses ONLY cells and index values from quarters before q:
  ta_last_lpsqm   last observed log psqm of that district and type (sources moved to one level), quarter < q
  ta_last_q       that quarter;  ta_stale = quarters between it and q;  ta_last_n = deals behind it
  ta_log_ratio    log index(q-1) - log index(last quarter), for the district's region and type
  ta_timeadj_psqm exp(ta_last_lpsqm + ta_log_ratio): the last price moved forward to q-1
  ta_stale_x_ratio, ta_mom (index q-2 -> q-1), ta_yoy (index q-5 -> q-1)
Model ptypes map to labeller types: apt -> apartment, plot -> plot, villa and bldg -> built.

  python 04_time_adjusted_features.py --cells work/cells.csv.gz --index work/time_index.csv \
      --q-from 20201 --q-to 20271 --out work/timeadj_features.csv
The trainer patch (05) joins this on (district key, ptype, quarter_id) when EXP contains "timeadj".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import MODEL_PTYPE, prev_q, q_diff

MIN_N = 3


def quarters(a: int, b: int):
    q = a
    while q <= b:
        yield q
        y, n = divmod(q, 10)
        q = y * 10 + n + 1 if n < 4 else (y + 1) * 10 + 1


def build(cells: pd.DataFrame, ix: pd.DataFrame, q_from: int, q_to: int) -> pd.DataFrame:
    c = cells[cells.n >= MIN_N].copy()
    c["w"] = c.n
    c["wl"] = c.log_psqm_adj * c.n
    per = (c.groupby(["type", "district_key", "quarter_id"])
           .agg(wl=("wl", "sum"), w=("w", "sum"), region=("region", "first")).reset_index())
    per["lp"] = per.wl / per.w
    reg = c.groupby("district_key").region.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else "unknown")
    ixd = {(t, r, q): v for t, r, q, v in ix[["type", "region", "quarter_id", "log_index"]].itertuples(index=False)}

    def I(t, r, q):
        if (t, r, q) in ixd:
            return ixd[(t, r, q)]
        if (t, "city", q) in ixd:
            return ixd[(t, "city", q)]
        # before the first index quarter the index is 0; after the last one, carry the last value
        qs = [k[2] for k in ixd if k[0] == t and k[1] == "city"]
        if not qs:
            return 0.0
        return 0.0 if q < min(qs) else ixd[(t, "city", max(q2 for q2 in qs if q2 <= q))]

    rows = []
    for (t, k), g in per.groupby(["type", "district_key"]):
        g = g.sort_values("quarter_id")
        qs, lps, ns = g.quarter_id.to_numpy(), g.lp.to_numpy(), g.w.to_numpy()
        r = reg.get(k, "unknown")
        for q in quarters(q_from, q_to):
            pos = np.searchsorted(qs, q) - 1             # last cell strictly before q
            if pos < 0:
                continue
            ql, lp, n = int(qs[pos]), float(lps[pos]), float(ns[pos])
            q1 = prev_q(q, 1)
            ratio = I(t, r, q1) - I(t, r, ql)
            rows.append(dict(type=t, district_key=k, quarter_id=q, ta_last_lpsqm=lp, ta_last_q=ql,
                             ta_stale=q_diff(q, ql), ta_last_n=n, ta_log_ratio=ratio,
                             ta_timeadj_psqm=float(np.exp(lp + ratio)), ta_stale_x_ratio=q_diff(q, ql) * ratio,
                             ta_mom=I(t, r, q1) - I(t, r, prev_q(q, 2)), ta_yoy=I(t, r, q1) - I(t, r, prev_q(q, 5)),
                             ta_region=r))
    f = pd.DataFrame(rows)
    out = []
    for t, pts in MODEL_PTYPE.items():
        for p in pts:
            out.append(f[f.type == t].assign(ptype=p))
    return pd.concat(out, ignore_index=True).drop(columns="type")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--q-from", type=int, default=20201)
    ap.add_argument("--q-to", type=int, default=20271)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cells = pd.read_csv(a.cells, low_memory=False)
    ix = pd.read_csv(a.index)
    f = build(cells, ix, a.q_from, a.q_to)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(a.out, index=False, encoding="utf-8-sig")
    print(f"saved {len(f):,} rows → {a.out}")
    print(f.groupby("ptype").agg(rows=("ta_stale", "size"), districts=("district_key", "nunique"),
                                 median_stale=("ta_stale", "median")).to_string())
    last = f[f.quarter_id == f.quarter_id.max()]
    print(f"\nAt {f.quarter_id.max()}: share of district-types whose last price is >= 3 quarters old:")
    print(last.groupby("ptype").ta_stale.apply(lambda s: round((s >= 3).mean(), 2)).to_string())


if __name__ == "__main__":
    main()
