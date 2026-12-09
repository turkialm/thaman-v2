"""
Rejected experiment (2026-12-09): does the apartment's floor improve the NYC unit comparables?
Floor parsed from apartment_number (5D -> 5, 106 -> 1, 6504 -> 65, PH -> top; 81% of unit sales).
Adjustment: slope x (log1p(floor) - building's mean log1p(floor) in history), Huber fit on 2025
(history < 2025), tested on 2026 (history < 2026).
Result: MedAPE 26.22 -> 26.12% (condo slope +0.19, co-op ~0); Bronx, Queens, Staten Island worse.
Bar was >= 1 point with no borough worse -> not adopted.

  python scripts/experiments/experiments_floor_level.py
"""
import sys, re, warnings; sys.path.insert(0, 'scripts/serving_fits'); warnings.filterwarnings('ignore')
import numpy as np, build_nyc_unit_comps as U
from sklearn.linear_model import HuberRegressor

def floor_of(apt, addr, nfl):
    s = str(apt) if isinstance(apt, str) and apt.strip() else (str(addr).split(",")[1] if "," in str(addr) else "")
    s = re.sub(r"^(UNIT|APT|APARTMENT|#|NO\.?)\s*", "", s.strip().upper())
    if s.startswith("PH"):
        return float(nfl) if nfl == nfl and nfl > 0 else np.nan
    m = re.match(r"^(\d+)([A-Z]+)?", s)
    if not m: return np.nan
    dg, let = m.group(1), m.group(2)
    if let: return float(dg) if len(dg) <= 2 else np.nan        # 5D, 12F
    if len(dg) == 3: return float(dg[0])                          # 106 -> 1
    if len(dg) == 4: return float(dg[:2])                         # 6504 -> 65
    return np.nan                                                 # 1-2 digits: unit number, not floor

d = U.load()
d["floor"] = [floor_of(a, b, n) for a, b, n in zip(d.apartment_number, d.address, d.numfloors)]
d.loc[(d.floor <= 0) | (d.floor > 110), "floor"] = np.nan
d["lf"] = np.log1p(d.floor)
print(f"floor parsed: {d.floor.notna().mean():.1%}  (coop {d[d.fam=='coop'].floor.notna().mean():.1%}, condo {d[d.fam=='condo'].floor.notna().mean():.1%})")

def resid(hist_end, t0, t1):
    hist = d[d.sale_date < hist_end]
    b, nta, bor, _, pts = U.fit(hist)
    t = d[(d.sale_date >= t0) & (d.sale_date < t1)].copy()
    est, grp = U.estimate(t, b, nta, bor, pts)
    ok = est.notna(); t = t[ok]; t["est"] = est[ok]; t["grp"] = grp[ok]
    bm = hist.groupby("bkey").lf.mean()                           # building's mean log-floor among past sales
    t["x"] = t.lf - t.bkey.map(bm)
    t["r"] = t.lp - t.est
    return t

fitset = resid("2025-01-01", "2025-01-01", "2026-01-01")
test = resid("2026-01-01", "2026-01-01", "2027-01-01")
pars = {}
for fam in ("coop", "condo"):
    f = fitset[(fitset.fam == fam) & fitset.x.notna()]
    h = HuberRegressor().fit(f[["x"]].clip(-2, 2), f.r)
    pars[fam] = float(h.coef_[0]); print(f"{fam}: n fit {len(f)}, slope {h.coef_[0]:+.3f} per log-floor vs building mean")
adj = test.apply(lambda r: pars[r.fam] * float(np.clip(r.x, -2, 2)) if r.x == r.x else 0.0, axis=1)
ape0 = np.abs(np.exp(-test.r) - 1); ape1 = np.abs(np.exp(-(test.r - adj)) - 1)
print(f"2026 test n {len(test)}: MedAPE {ape0.median():.2%} -> {ape1.median():.2%}; on rows with floor+building ({test.x.notna().sum()}): "
      f"{ape0[test.x.notna()].median():.2%} -> {ape1[test.x.notna()].median():.2%}")
print("by borough", {b: (round(ape0[test.borough == b].median()*100, 1), round(ape1[test.borough == b].median()*100, 1)) for b in range(1, 6)})
print("by family", {f: (round(ape0[test.fam == f].median()*100, 1), round(ape1[test.fam == f].median()*100, 1)) for f in ("coop", "condo")})
