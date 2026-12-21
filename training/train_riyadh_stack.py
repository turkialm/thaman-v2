"""
THAMAN Riyadh Model — Stack Training v2
========================================
Trains on open data only: REGA district sales indicators, MOJ sale deeds (open.data.gov.sa), GASTAT indices,
open map features. No Suhail deals (v17, 2026-12-18: its terms forbid use without written consent) and no
listing data (no for-sale listings, no SA_Aqar rental listings).

Run:  python training/train_riyadh_stack.py
"""

import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree as _cKDTree
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

warnings.filterwarnings("ignore")

BASE  = Path(__file__).parent.parent
PROC  = BASE / "data" / "processed"
import shutil
# v14 CANDIDATE (= v13 recipe, VARIANT=A, trained through 2025, holdout = all of 2026).
# Never touches the live model; scores live v13 on the identical 2026 rows (comparison.json).
VARIANT = os.environ.get("VARIANT", "A").upper()
# Phase 2 experiments: CAND_DIR picks the output folder, EXP is a comma list of single changes
# (docs/EXPERIMENTS.csv). Default = the v14 recipe exactly.
MDIR  = BASE / "models" / "candidates" / os.environ.get("CAND_DIR", "riyadh_v14")
EXP   = {e for e in os.environ.get("EXP", "").split(",") if e}
_CUT  = int(os.environ.get("CUTOFF", "20261"))
# v17: no Suhail input at all (its extension rows and the log_suhail_n_trans feature are gone; EXP=nosuhail is
# accepted and does nothing). mojhold / mojext: MOJ open deeds
# (data/processed/riyadh_moj_deeds.csv <- scripts/data_riyadh/clean_moj_deeds.py; area rule < 250 m2 = apartment, else plot)
# as district x type x quarter cells: mojhold adds 2026 Q1-Q2 (holdout only), mojext also 2025 Q4.
_MOJ_DEEDS = Path(os.environ.get("MOJ_DEEDS", BASE / "data/processed/riyadh_moj_deeds.csv"))
EB_K  = float(os.environ.get("EB_K", "3"))
SEED  = int(os.environ.get("SEED", "42"))
MDIR.mkdir(parents=True, exist_ok=True)
if not (MDIR / "riyadh_meta.json").exists():          # start from live meta (inference lookups)
    shutil.copy(BASE / "models" / "riyadh_meta.json", MDIR / "riyadh_meta.json")
NEWD = BASE / "data" / "new_data_2026-12-09" / "riyadh"
# ── Feature list ─────────────────────────────────────────────────────────────

FEATURES = [
    # Location
    "district_lat", "district_lon",
    # Property type
    "is_apartment", "is_villa", "is_residential_plot", "is_building",
    # Metro transit (old slot — dist_metro_m/log/bus_stops_500m handled by v10 block below)
    "metro_stations_1km",
    "nearest_metro_line_num", "nearest_metro_type_cd", "dist_metro_line1_m",
    # Bus (old slot — bus_stops_500m in v10 block; keep dist_bus_m if present)
    "dist_bus_m", "log_dist_bus_m", "brt_stops_500m",
    # Traffic
    "dist_major_intersection_m", "log_dist_intersection_m",
    "intersections_1km", "intersections_500m",
    # Commercial
    "commercial_count_1km", "commercial_density_score",
    "district_commercial_count", "district_commercial_mix",
    "hypermarket_count_1km", "supermarket_count_1km",
    "bank_count_1km", "restaurant_count_1km",
    "hotel_count_1km", "gas_station_count_1km",
    # Air quality
    "no2_nearest_mean", "so2_nearest_mean", "pm10_nearest_mean",
    "o3_nearest_mean", "dist_air_station_m", "air_quality_score",
    # Macro / price index
    "rei_residential_qtr_idx", "rei_apt_idx",
    "rei_yoy_change", "rei_qoq_change",
    "rei_type_idx",             # v8: type-matched REI (apt→Apt, villa→Villa, plot→Plot, bldg→Floor)
    # Geographic hub distances (v9) — explicit hub proximity (lat/lon alone too coarse for trees)
    "dist_kafd_m", "log_dist_kafd_m",           # KAFD (premium zone, corr=-0.517)
    "dist_old_city_m", "log_dist_old_city_m",   # historic core
    "dist_industrial_m", "log_dist_industrial_m", # industrial zone (negative premium)
    "dist_airport_m", "log_dist_airport_m",     # airport proximity
    # Riyadh Metro (v10) — 94 stations, 6 lines, opened Dec 2024 (Vision 2030)
    "dist_metro_m", "log_dist_metro_m",         # nearest metro station
    "metro_500m", "metro_1km",                  # walkable / near metro
    "nearest_metro_line",                        # line ordinal 1-6 (Blue=1 … Purple=6)
    "bus_stops_500m",                            # bus stop density (transit richness)
    "avg_saudi_salary_yr", "salary_yoy_change",
    # District aggregates
    "district_median_price_sqm", "district_transaction_volume",
    "district_price_vs_city_avg", "district_price_trend_slope",
    "district_median_price_apt_sqm",
    # Target-encoded
    "district_encoded", "district_type_encoded",
    "district_apt_encoded", "district_recent_encoded", "district_apt_recent_encoded",
    # Time
    "sale_year", "sale_quarter_sin", "sale_quarter_cos",
    "log_deed_count",
    # QoL POI proximity & density (mosques, malls, schools, hospitals, parks, entertainment)
    "dist_mosque_m", "log_dist_mosque_m", "mosque_count_500m",
    "dist_mall_m", "log_dist_mall_m", "mall_count_500m",
    "dist_school_m", "log_dist_school_m", "school_count_500m",
    "dist_hospital_m", "log_dist_hospital_m", "hospital_count_500m",
    "dist_park_m", "log_dist_park_m", "park_count_500m",
    "dist_entertain_m", "log_dist_entertain_m", "entertain_count_500m",
    # Connectivity
    "riyadh_connectivity_score",
    # New QoL POIs (OSM, May 2026)
    "dist_pharmacy_m", "log_dist_pharmacy_m", "pharmacy_count_500m",
    "dist_gym_m", "log_dist_gym_m", "gym_count_500m",
    "dist_coffee_m", "log_dist_coffee_m", "coffee_count_500m",
    "dist_clinic_m", "log_dist_clinic_m", "clinic_count_500m",
    "dist_university_m", "log_dist_university_m", "university_count_500m",
    "dist_supermarket_m", "log_dist_supermarket_m", "supermarket_count_500m",
    "dist_cinema_m", "log_dist_cinema_m", "cinema_count_500m",
    "dist_sports_m", "log_dist_sports_m", "sports_count_500m",
    # District temporal lag features (v4 — computed in training script)
    "district_lag1q_median_psqm",   # district median price last quarter
    "district_lag2q_median_psqm",   # district median price 2 quarters ago
    "district_lag_momentum",        # lag1 − lag2 (price trend direction)
    # v11: type-stratified lags + data-density signal
    "district_type_lag1q_psqm",     # lag-1q median per district × property_type
    "district_type_lag2q_psqm",     # lag-2q median per district × property_type
    "district_lag1q_std_psqm",      # lag-1q price std dev (volatility / sparse-market signal)
]

TARGET = "sale_price_sar_sqm"
GROUP_COL = "district_ar"

# ── Hyperparameters ───────────────────────────────────────────────────────────

XGB_PARAMS = dict(
    n_estimators=1500, learning_rate=0.03, max_depth=5,
    min_child_weight=5, subsample=0.7, colsample_bytree=0.7,
    gamma=0.2, reg_alpha=0.5, reg_lambda=2.0,
    tree_method="hist", random_state=SEED,
)
LGB_PARAMS = dict(
    n_estimators=1500, learning_rate=0.03, max_depth=5,
    min_child_samples=10, subsample=0.7, colsample_bytree=0.7,
    min_split_gain=0.2, reg_alpha=0.5, reg_lambda=2.0,
    random_state=SEED, verbose=-1,
)
CAT_PARAMS = dict(
    iterations=1500, learning_rate=0.03, depth=5,
    l2_leaf_reg=2.0, random_strength=0.2, bagging_temperature=0.5,
    random_seed=SEED, verbose=0,
)


def medape(y_true, y_pred):
    return float(np.median(np.abs((np.expm1(y_pred) - np.expm1(y_true)) / np.expm1(y_true))) * 100)


def mae_sar(y_true, y_pred):
    return float(np.mean(np.abs(np.expm1(y_pred) - np.expm1(y_true))))


_TYPE_KEYS = ["quarter_id", "district_ar", "is_apartment", "is_villa", "is_residential_plot", "is_building"]
_AR2T = {"شقة": "apt", "فيلا": "villa", "قطعة أرض-سكنى": "plot", "عمارة": "bldg"}


def _district_template(frame):
    """Latest row per district, for copying static district features onto appended rows. Fully
    keyed stable sort: on quarter_id alone, ties (several types in the last quarter) made the pick
    arbitrary and training non-reproducible (ledger L-11)."""
    return frame.sort_values(_TYPE_KEYS, kind="mergesort").groupby("district_ar", as_index=False).last()


def _typed_encoding(frame, ext):
    """typedtmpl: district_type_encoded is per district × type, but the template copied one type's
    value onto every type. Use each type's latest value (keep the template's if the type is unseen)."""
    t = np.select([frame.is_apartment == 1, frame.is_villa == 1, frame.is_residential_plot == 1,
                   frame.is_building == 1], ["apt", "villa", "plot", "bldg"], "other")
    dte = (frame.assign(_t=t).sort_values(["quarter_id", "district_ar", "_t"], kind="mergesort")
                .groupby(["district_ar", "_t"])["district_type_encoded"].last())
    et = ext["typecategoryar"].map(_AR2T).fillna("other")
    return [dte.get((d, k), v) for d, k, v in zip(ext["district_ar"], et, ext["district_type_encoded"])]


# ── Load data ─────────────────────────────────────────────────────────────────

print("Loading features_riyadh_v2.csv...")
df = pd.read_csv(PROC / "features_riyadh_v2.csv", encoding="utf-8-sig")
print(f"  Rows: {len(df)} | Cols: {len(df.columns)}")

# ── Fix 2024 quarter_id encoding bug ─────────────────────────────────────────
# 2024 rows have quarter stored as full quarter_id (20241/20243/20244) instead of
# quarter number (1/3/4), so quarter_id = year*10 + quarter = 2024*10 + 20241 = 40481.
# Correct: use year*10 + (quarter % 10) for those rows.
bug_mask = df["quarter_id"] >= 40000
if bug_mask.sum() > 0:
    df.loc[bug_mask, "quarter_id"] = (
        df.loc[bug_mask, "year"] * 10 + df.loc[bug_mask, "quarter"] % 10
    ).astype(int)
    print(f"  Fixed {bug_mask.sum()} rows with corrupt quarter_id (2024 data restored to training)")

# ── v13: fill quarters missing from the base table with typed district aggregates ──
# (REGA sales indicators = same format as the original files; adds 2024 Q2)
_typed = pd.read_csv(PROC / "riyadh_typed_aggregates.csv", encoding="utf-8-sig")
_typed = _typed[(_typed.level == "district") & _typed.type_ar.isin(["شقة", "فيلا", "قطعة أرض-سكنى", "عمارة"])]
_typed["quarter_id"] = _typed.year * 10 + _typed.quarter
if {"mojhold", "mojext"} & EXP:
    _mq = {20261, 20262} | ({20254} if "mojext" in EXP else set())
    _m = pd.read_csv(_MOJ_DEEDS, encoding="utf-8-sig")
    _m = _m[_m.q.isin(_mq)].drop_duplicates("deal_ref")
    _m["type_ar"] = np.where(_m.type == "apartment", "شقة", "قطعة أرض-سكنى")
    _mc = (_m.groupby(["district_ar", "q", "type_ar"]).psqm.agg(["median", "size"]).reset_index()
             .rename(columns={"q": "quarter_id", "median": "avg_psqm", "size": "deed_counts"}))
    _mc["year"], _mc["quarter"], _mc["level"] = _mc.quarter_id // 10, _mc.quarter_id % 10, "district"
    _typed = pd.concat([_typed, _mc], ignore_index=True)
    print(f"  MOJ cells: {len(_mc)} (>=1 deed) for quarters {sorted(_mq)}")
_have = set(df["quarter_id"].dropna().astype(int))
_gap = _typed[~_typed.quarter_id.isin(_have) & _typed.avg_psqm.between(500, 50_000) & (_typed.deed_counts >= 3)]
if len(_gap):
    _tmpl = _district_template(df)
    _g = _gap.rename(columns={"type_ar": "typecategoryar", "avg_psqm": TARGET})[
        ["district_ar", "year", "quarter", "quarter_id", "typecategoryar", TARGET, "deed_counts"]]
    _keep = [c for c in _tmpl.columns if c not in _g.columns and c not in (
        "sale_year", "sale_quarter", "sale_quarter_sin", "sale_quarter_cos", "log_deed_count",
        "is_apartment", "is_villa", "is_residential_plot", "is_building", "district_lag1q_median_psqm",
        "district_lag2q_median_psqm", "district_lag_momentum", "district_type_lag1q_psqm",
        "district_type_lag2q_psqm", "district_lag1q_std_psqm", "_ptype")]
    _g = _g.merge(_tmpl[["district_ar"] + _keep], on="district_ar", how="inner")
    if "typedtmpl" in EXP:
        _g["district_type_encoded"] = _typed_encoding(df, _g)
    _q = _g["quarter"].astype(int).values
    _g["sale_year"], _g["sale_quarter"] = _g["year"].astype(int), _q
    _g["sale_quarter_sin"], _g["sale_quarter_cos"] = np.sin(2 * np.pi * _q / 4), np.cos(2 * np.pi * _q / 4)
    _g["log_deed_count"] = np.log1p(_g["deed_counts"])
    for _c, _t in [("is_apartment", "شقة"), ("is_villa", "فيلا"), ("is_residential_plot", "قطعة أرض-سكنى"), ("is_building", "عمارة")]:
        _g[_c] = (_g["typecategoryar"] == _t).astype(int)
    df = pd.concat([df, _g], ignore_index=True)
    print(f"  v13 gap fill: +{len(_g)} rows for quarters {sorted(_g.quarter_id.unique().tolist())}")

# ── Type-specific REI index (v8) ─────────────────────────────────────────────
# Existing rei_apt_idx applies apartment index to ALL property types.
# rei_type_idx: correct type-matched REI per row.
_REI_SECTOR_PATH = BASE / "data" / "raw" / "real-estate-price-index-by-sector-2023-100.csv"
if _REI_SECTOR_PATH.exists():
    _rei_df = pd.read_csv(_REI_SECTOR_PATH, sep=";")
    _rei_df = _rei_df[(_rei_df["Measure"] == "Index") & (_rei_df["Quarter"].str.startswith("Q"))].copy()
    _sector_map = {
        "Residential: Apartment":         "apartment",
        "Residential: Villa":             "villa",
        "Residential: Residential Plot":  "residential_plot",
        "Residential: Floor":             "building",
    }
    _rei_df = _rei_df[_rei_df["Sector"].isin(_sector_map)].copy()
    _rei_df["ptype"]      = _rei_df["Sector"].map(_sector_map)
    _rei_df["quarter_id"] = (_rei_df["Year"].astype(str) + _rei_df["Quarter"].str[1]).astype(int)
    # pivot: quarter_id × ptype → index value
    _rei_pivot = _rei_df.pivot_table(index="quarter_id", columns="ptype", values="value", aggfunc="first")
    # global fallbacks per type (mean of available values)
    _rei_glob = _rei_pivot.mean().to_dict()

    def _get_rei_type(row):
        """Return type-specific REI for this row's property type and quarter."""
        if row["is_apartment"] == 1:     pt = "apartment"
        elif row["is_villa"] == 1:       pt = "villa"
        elif row["is_residential_plot"] == 1: pt = "residential_plot"
        elif row["is_building"] == 1:    pt = "building"
        else:                            pt = "apartment"  # fallback
        qid = int(row["quarter_id"]) if not pd.isna(row["quarter_id"]) else 0
        if qid in _rei_pivot.index and pt in _rei_pivot.columns:
            val = _rei_pivot.loc[qid, pt]
            if not pd.isna(val):
                return float(val)
        return float(_rei_glob.get(pt, 100.0))

    df["rei_type_idx"] = df.apply(_get_rei_type, axis=1)
    print(f"  rei_type_idx: {df['rei_type_idx'].nunique()} unique values | "
          f"apt={df[df['is_apartment']==1]['rei_type_idx'].mean():.1f} "
          f"villa={df[df['is_villa']==1]['rei_type_idx'].mean():.1f} "
          f"plot={df[df['is_residential_plot']==1]['rei_type_idx'].mean():.1f}")
else:
    df["rei_type_idx"] = 100.0
    print("  rei_type_idx: sector REI file not found, defaulting to 100")

# ── Geographic hub distance features (v9) ────────────────────────────────────
# Explicit distance to key economic hubs — corr(dist_kafd, psqm)=-0.517
# Trees need many splits to rediscover this from raw lat/lon; explicit = cleaner signal.
_HUBS = {
    "kafd":       (24.771, 46.637),   # King Abdullah Financial District (premium zone)
    "old_city":   (24.690, 46.722),   # Historical Qasr Al-Hokm / Dira (traditional centre)
    "industrial": (24.620, 46.873),   # Industrial City (eastern industrial zone — negative premium)
    "airport":    (24.957, 46.699),   # King Khalid International Airport
}
_DEG2M_V9 = 111_000.0
for _hub, (_hlat, _hlon) in _HUBS.items():
    _col = f"dist_{_hub}_m"
    df[_col] = np.sqrt((df["district_lat"] - _hlat)**2 + (df["district_lon"] - _hlon)**2) * _DEG2M_V9
    df[f"log_{_col}"] = np.log1p(df[_col])
print(f"  Hub distances: {list(_HUBS.keys())} | kafd corr={df['dist_kafd_m'].corr(df[TARGET]):.3f}")

# ── Riyadh Metro + Bus transit features (v10) ────────────────────────────────
# 94 metro stations (6 lines, opened Dec 2024); 3,010 bus stops
_METRO_GJ  = BASE / "data/raw/metro-stations-in-riyadh-by-metro-line-and-station-type-2024.geojson"
_BUS_GJ    = BASE / "data/raw/bus-stops-in-riyadh-by-bus-route-direction-and-shelter-type-2024.geojson"
_DEG2M_V10 = 111_000.0

with open(_METRO_GJ) as _f:
    _metro_feats = json.load(_f)["features"]
_LINE_ORD = {"Line1": 1, "Line2": 2, "Line3": 3, "Line4": 4, "Line5": 5, "Line6": 6}
_metro_lats = np.array([_s["geometry"]["coordinates"][1] for _s in _metro_feats])
_metro_lons = np.array([_s["geometry"]["coordinates"][0] for _s in _metro_feats])
_metro_lines = np.array([_LINE_ORD.get(_s["properties"]["metro_line_cd"], 0) for _s in _metro_feats])
_metro_pts  = np.column_stack([_metro_lats, _metro_lons])
_metro_tree = _cKDTree(_metro_pts)

with open(_BUS_GJ) as _f:
    _bus_feats = json.load(_f)["features"]
_bus_pts = np.array([[_b["geometry"]["coordinates"][1], _b["geometry"]["coordinates"][0]]
                     for _b in _bus_feats])
_bus_tree = _cKDTree(_bus_pts)

_500m_deg = 500.0 / _DEG2M_V10

# Per unique district centroid → map back to df rows
_dist_metro = {}
_dist_keys  = df[["district_ar", "district_lat", "district_lon"]].drop_duplicates()
for _, _row in _dist_keys.iterrows():
    _pt = np.array([[_row["district_lat"], _row["district_lon"]]])
    _dd, _di = _metro_tree.query(_pt, k=1)
    _dm   = float(_dd[0]) * _DEG2M_V10
    _line = int(_metro_lines[_di[0]])
    _nb   = int(_bus_tree.query_ball_point(_pt[0], r=_500m_deg, return_length=True))
    _dist_metro[_row["district_ar"]] = (_dm, _line, _nb)

df["dist_metro_m"]       = df["district_ar"].map(lambda d: _dist_metro.get(d, (np.nan, 0, 0))[0])
df["log_dist_metro_m"]   = np.log1p(df["dist_metro_m"].fillna(df["dist_metro_m"].median()))
df["metro_500m"]         = (df["dist_metro_m"] < 500).astype(int)
df["metro_1km"]          = (df["dist_metro_m"] < 1000).astype(int)
df["nearest_metro_line"] = df["district_ar"].map(lambda d: _dist_metro.get(d, (np.nan, 0, 0))[1])
df["bus_stops_500m"]     = df["district_ar"].map(lambda d: _dist_metro.get(d, (np.nan, 0, 0))[2])

_metro_corr = df["dist_metro_m"].corr(df[TARGET])
_m500 = df["metro_500m"].mean() * 100
_m1km = df["metro_1km"].mean() * 100
print(f"  Metro: 94 stations | dist_metro corr={_metro_corr:.3f} | "
      f"metro_500m={_m500:.1f}% | metro_1km={_m1km:.1f}% | bus_stops_500m median={df['bus_stops_500m'].median():.0f}")

# ── District temporal lag features ───────────────────────────────────────────
# Compute district median price per quarter, then lag-1 and momentum.
# Computed pre-split so all quarters are available, but each row only sees past quarters.
_qseq = sorted(df["quarter_id"].unique())
_qprev = {q: _qseq[i - 1] for i, q in enumerate(_qseq) if i > 0}   # q → q-1 map

_dist_qmed = (
    df.groupby(["district_ar", "quarter_id"])[TARGET]
    .median()
    .rename("_dq_med")
    .reset_index()
)
_dist_qmed.columns = ["district_ar", "quarter_id", "_dq_med"]

def _lag_med(row):
    pq = _qprev.get(row["quarter_id"])
    if pq is None:
        return np.nan
    match = _dist_qmed[(
        _dist_qmed["district_ar"] == row["district_ar"]) &
        (_dist_qmed["quarter_id"] == pq)]["_dq_med"]
    return float(match.iloc[0]) if len(match) else np.nan

def _lag2_med(row):
    pq  = _qprev.get(row["quarter_id"])
    ppq = _qprev.get(pq) if pq else None
    if ppq is None:
        return np.nan
    match = _dist_qmed[(
        _dist_qmed["district_ar"] == row["district_ar"]) &
        (_dist_qmed["quarter_id"] == ppq)]["_dq_med"]
    return float(match.iloc[0]) if len(match) else np.nan

print("  Computing district lag features...")
# Vectorised merge is faster than row-apply
_lag1_df = _dist_qmed.copy()
_lag1_df["quarter_id"] = _lag1_df["quarter_id"].map(
    {v: k for k, v in _qprev.items()})  # shift: value becomes next quarter's lag
_lag1_df = _lag1_df.dropna(subset=["quarter_id"]).rename(columns={"_dq_med": "district_lag1q_median_psqm"})

_lag2_df = _dist_qmed.copy()
_qprev2 = {q: _qseq[i - 2] for i, q in enumerate(_qseq) if i > 1}
_lag2_df["quarter_id"] = _lag2_df["quarter_id"].map(
    {v: k for k, v in _qprev2.items()})
_lag2_df = _lag2_df.dropna(subset=["quarter_id"]).rename(columns={"_dq_med": "district_lag2q_median_psqm"})

df = df.merge(_lag1_df[["district_ar","quarter_id","district_lag1q_median_psqm"]],
              on=["district_ar","quarter_id"], how="left")
df = df.merge(_lag2_df[["district_ar","quarter_id","district_lag2q_median_psqm"]],
              on=["district_ar","quarter_id"], how="left")
df["district_lag_momentum"] = df["district_lag1q_median_psqm"] - df["district_lag2q_median_psqm"]

lag_fill_pct = df["district_lag1q_median_psqm"].notna().mean() * 100
print(f"  Lag-1 fill rate: {lag_fill_pct:.1f}%")

# ── v11: type-stratified lags + volatility + density ─────────────────────────
print("  Computing v11 features (type-stratified lag + std)...")

# Infer property type per row (for grouping)
_type_col = pd.Series("other", index=df.index)
_type_col[df["is_apartment"] == 1]        = "apt"
_type_col[df["is_villa"] == 1]            = "villa"
_type_col[df["is_residential_plot"] == 1] = "plot"
_type_col[df["is_building"] == 1]         = "bldg"
df["_ptype"] = _type_col

# district × type × quarter → median psqm + std
_dtq_agg = (
    df.groupby(["district_ar", "_ptype", "quarter_id"])[TARGET]
    .agg(["median", "std"])
    .reset_index()
    .rename(columns={"median": "_dtq_med", "std": "_dtq_std"})
)
_dtq_dict   = {(r["district_ar"], r["_ptype"], r["quarter_id"]): r["_dtq_med"]
               for _, r in _dtq_agg.iterrows()}
_dtq_std_dict = {(r["district_ar"], r["_ptype"], r["quarter_id"]): r["_dtq_std"]
                 for _, r in _dtq_agg.iterrows()}
# leakfix: the fill median must come from training quarters only (it used all rows, holdout too)
_city_med_v11 = float(df.loc[df["quarter_id"] < _CUT, TARGET].median()) if "leakfix" in EXP else float(df[TARGET].median())

# lag-1 type-stratified median
def _dtq_lag1(row):
    pq = _qprev.get(row["quarter_id"])
    if pq is None: return np.nan
    return _dtq_dict.get((row["district_ar"], row["_ptype"], pq), np.nan)

def _dtq_lag2(row):
    pq  = _qprev.get(row["quarter_id"])
    ppq = _qprev.get(pq) if pq else None
    if ppq is None: return np.nan
    return _dtq_dict.get((row["district_ar"], row["_ptype"], ppq), np.nan)

def _dq_lag1_std(row):
    pq = _qprev.get(row["quarter_id"])
    if pq is None: return np.nan
    return _dtq_std_dict.get((row["district_ar"], row["_ptype"], pq), np.nan)

df["district_type_lag1q_psqm"] = df.apply(_dtq_lag1, axis=1)
df["district_type_lag2q_psqm"] = df.apply(_dtq_lag2, axis=1)
df["district_lag1q_std_psqm"]  = df.apply(_dq_lag1_std, axis=1)

# city × type × quarter median and deed count per district × type × quarter (for typedfill / ebshrink)
_ctq = df.groupby(["_ptype", "quarter_id"])[TARGET].median().to_dict()
_dtq_n = df.groupby(["district_ar", "_ptype", "quarter_id"])["deed_counts"].sum().to_dict() if "deed_counts" in df else {}

def _ct_lag(row, k):
    q = row["quarter_id"]
    for _ in range(k):
        q = _qprev.get(q)
        if q is None:
            return np.nan
    return _ctq.get((row["_ptype"], q), np.nan)

if "ebshrink" in EXP:
    # empirical Bayes: n deeds of evidence for the district × type lag, K pseudo-deeds of the
    # city × type lag of the same quarter: (n·m_dt + K·m_ct) / (n + K)
    for col, k in (("district_type_lag1q_psqm", 1), ("district_type_lag2q_psqm", 2)):
        def _shr(row, col=col, k=k):
            q = row["quarter_id"]
            for _ in range(k):
                q = _qprev.get(q)
                if q is None:
                    return row[col]
            m_ct = _ctq.get((row["_ptype"], q), np.nan)
            n = float(_dtq_n.get((row["district_ar"], row["_ptype"], q), 0) or 0)
            if pd.isna(row[col]) or pd.isna(m_ct):
                return row[col]
            return (n * row[col] + EB_K * m_ct) / (n + EB_K)
        df[col] = df.apply(_shr, axis=1)

if "reifix" in EXP:
    # Audit 2026-12-17 (data plan, finding 5): the table's REI columns mix GASTAT Index, QoQ and YoY rows (the
    # feature step never filters Measure == "Index"), so they jump between quarters. Rebuilt from the GASTAT file,
    # Index rows only, point in time: a sale in quarter q gets the latest published quarter BEFORE q; yoy / qoq are
    # computed on that quarter; NaN (-> 0 below) where no earlier quarter exists. Serving uses the same rule.
    _r = pd.read_csv(_REI_SECTOR_PATH, sep=";")
    _r = _r[(_r.Periodicity == "Quarterly") & (_r.Measure == "Index")
            & _r.Sector.isin(["Residential: Total", "Residential: Apartment"])]
    _r = (_r.assign(q=_r.Year.astype(int) * 10 + _r.Quarter.str[1].astype(int))
            .pivot_table(index="q", columns="Sector", values="value").sort_index())
    _tot, _apt = _r["Residential: Total"], _r["Residential: Apartment"]
    _qs = _tot.index.to_numpy()

    def _rei_at(q):
        k = np.searchsorted(_qs, q, side="left") - 1          # strictly before q
        if k < 0:
            return (np.nan,) * 4
        t = _tot.iloc[k]
        return (t, _apt.iloc[k], t / _tot.iloc[k - 4] - 1 if k >= 4 else np.nan,
                t / _tot.iloc[k - 1] - 1 if k >= 1 else np.nan)
    _rv = {q: _rei_at(int(q)) for q in df["quarter_id"].unique()}
    for _j, _c in enumerate(["rei_residential_qtr_idx", "rei_apt_idx", "rei_yoy_change", "rei_qoq_change"]):
        df[_c] = df["quarter_id"].map(lambda q, j=_j: _rv[q][j])
    print(f"  reifix: REI rebuilt (Index rows, lag 1), source {_qs.min()}-{_qs.max()}; "
          f"holdout uses {_qs[np.searchsorted(_qs, df.quarter_id.max(), side='left') - 1]}")

if "timeadj" in EXP:
    # Time-adjusted district price (research_notes/retrain_2026-12, scripts 01-04): the last observed
    # same-type price of the district from MOJ open deeds / REGA indicators (v17: no Suhail), moved forward
    # to the previous quarter by a type x area price index. Every value uses quarters BEFORE the row's quarter.
    # villa and bldg share the "built" evidence (REGA only), so a frozen villa lag still gets a current price.
    import re as _re
    def _tk(s):
        s = _re.sub(r"^\s*حي\s*/?\s*", "", str(s or "").strip())
        s = _re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
        s = _re.sub(r"[\u064B-\u0652]", "", s)
        return _re.sub(r"\s+", " ", s).strip()
    _ta = pd.read_csv(os.environ["TIMEADJ_CSV"], encoding="utf-8-sig")
    _TA_COLS = ["ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
    _ta = _ta.drop_duplicates(["district_key", "ptype", "quarter_id"]).set_index(["district_key", "ptype", "quarter_id"])
    _key = pd.MultiIndex.from_arrays([df["district_ar"].map(_tk), df["_ptype"], df["quarter_id"].astype(int)])
    for _c in _TA_COLS:
        df[_c] = _ta[_c].reindex(_key).to_numpy()
    if "timeadjplots" in EXP:
        # residential plots only: other types keep v18 behaviour (features missing -> 0, as at serving)
        df.loc[df["_ptype"] != "plot", _TA_COLS] = np.nan
    df["log_ta_timeadj_psqm"] = np.log(df["ta_timeadj_psqm"])
    FEATURES += ["log_ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
    print(f"  timeadj fill rate: {df['ta_timeadj_psqm'].notna().mean() * 100:.1f}% "
          f"(train {df.loc[df.quarter_id < _CUT, 'ta_timeadj_psqm'].notna().mean() * 100:.1f}%, "
          f"holdout {df.loc[df.quarter_id >= _CUT, 'ta_timeadj_psqm'].notna().mean() * 100:.1f}%)")
    if "timeadjstale3" in EXP:
        # the district x type lag takes the time-adjusted price only where the district's own last same-type
        # cell is >= 3 quarters before the row (or there is none); serving applies the same rule to the
        # served lag map's cell quarter (research_notes/retrain_2026-12/scripts/08_score_pit_timeadj.py)
        _qi = lambda q: (int(q) // 10) * 4 + int(q) % 10  # noqa: E731
        _cells_q = {}
        for (_d, _t, _q) in _dtq_dict:
            _cells_q.setdefault((_d, _t), []).append(_qi(_q))
        _cells_q = {k: np.sort(v) for k, v in _cells_q.items()}
        def _lag_age(row):
            a = _cells_q.get((row["district_ar"], row["_ptype"]))
            if a is None:
                return 99
            i = np.searchsorted(a, _qi(row["quarter_id"])) - 1
            return 99 if i < 0 else _qi(row["quarter_id"]) - int(a[i])
        _age = df.apply(_lag_age, axis=1)
        _m = (_age >= 3) & df["ta_timeadj_psqm"].notna()
        df.loc[_m, "district_type_lag1q_psqm"] = df.loc[_m, "ta_timeadj_psqm"]
        print(f"  timeadjstale3: lag replaced on {_m.mean() * 100:.1f}% of rows "
              f"(train {_m[df.quarter_id < _CUT].mean() * 100:.1f}%, holdout {_m[df.quarter_id >= _CUT].mean() * 100:.1f}%)")
    if "timeadjfill" in EXP:
        # a missing district x type lag takes the time-adjusted price before any city-level fallback
        df["district_type_lag1q_psqm"] = df["district_type_lag1q_psqm"].fillna(df["ta_timeadj_psqm"])

if "typedfill" in EXP:
    # a missing district × type lag falls back to the same type's city lag, not to the
    # district's all-type median (plots and apartments differ several-fold in SAR/m²)
    df["district_type_lag1q_psqm"] = df["district_type_lag1q_psqm"].fillna(df.apply(_ct_lag, axis=1, k=1))
    df["district_type_lag2q_psqm"] = df["district_type_lag2q_psqm"].fillna(df.apply(_ct_lag, axis=1, k=2))

# 2025 policy shocks (dates from reports/Riyadh property data sources.md). Each flag is 0 before the
# event's quarter, so a row only sees events announced by its own quarter (point in time).
if "metroopen" in EXP:
    # Riyadh Metro lines opened 1 Dec 2024 - 5 Jan 2025: near-station premium only once trains run
    df["metro_open_1km"] = ((df["dist_metro_m"] < 1000) & (df["quarter_id"] >= 20251)).astype(int)
    FEATURES.append("metro_open_1km")
if "landpolicy" in EXP:
    # north land release (29-31 Mar 2025 decisions), white-land-tax zones (27 Aug 2025),
    # Tawazoun state plots (Sep-Dec 2025 lotteries)
    _WLT = {"الملقا", "حطين", "النخيل", "الياسمين", "الصحافة", "السليمانية"}
    _TAW = {"القيروان", "الملقا", "النخيل", "النرجس", "نمار", "ضاحية نمار", "الرمال", "الجنادرية"}
    df["north_post_release"] = ((df["district_lat"] > 24.78) & (df["quarter_id"] >= 20252)).astype(int)
    df["wlt_zone_post"] = (df["district_ar"].isin(_WLT) & (df["quarter_id"] >= 20253)).astype(int)
    df["tawazoun_post"] = (df["district_ar"].isin(_TAW) & (df["quarter_id"] >= 20254)).astype(int)
    FEATURES += ["north_post_release", "wlt_zone_post", "tawazoun_post"]

if "nbrlag" in EXP:
    # Spatial lag: median previous-quarter SAR/m² of the same type in the 5 nearest OTHER districts
    # that traded it (≤ 10 nearest searched). Uses only the previous quarter: no target leakage.
    from scipy.spatial import cKDTree
    _cent = df.groupby("district_ar")[["district_lat", "district_lon"]].median().dropna()
    _names = _cent.index.to_numpy()
    _xy = np.c_[_cent.district_lat.to_numpy(), _cent.district_lon.to_numpy() * np.cos(np.radians(24.7))]
    _, _nn = cKDTree(_xy).query(_xy, k=min(11, len(_xy)))
    _nbrs = {_names[i]: [_names[j] for j in row if j != i] for i, row in enumerate(_nn)}

    def _nbr_lag(row):
        pq = _qprev.get(row["quarter_id"])
        if pq is None:
            return np.nan
        vals = [_dtq_dict.get((n, row["_ptype"], pq)) for n in _nbrs.get(row["district_ar"], [])]
        vals = [v for v in vals if v is not None and not pd.isna(v)][:5]
        return float(np.median(vals)) if vals else np.nan
    df["nbr_type_lag1q_psqm"] = df.apply(_nbr_lag, axis=1)
    FEATURES.append("nbr_type_lag1q_psqm")

# Fill NaN with district-level lag or city median
df["district_type_lag1q_psqm"].fillna(df["district_lag1q_median_psqm"].fillna(_city_med_v11), inplace=True)
df["district_type_lag2q_psqm"].fillna(df["district_lag2q_median_psqm"].fillna(_city_med_v11), inplace=True)
df["district_lag1q_std_psqm"].fillna(df["district_lag1q_std_psqm"].median(), inplace=True)

v11_fill = df["district_type_lag1q_psqm"].notna().mean() * 100
print(f"  district_type_lag1q fill rate: {v11_fill:.1f}%")

df.drop(columns=["_ptype"], inplace=True, errors="ignore")

if VARIANT == "B":   # v13b: candidate new district-level features
    _nf = pd.read_csv(PROC / "riyadh_district_new_features.csv", encoding="utf-8-sig").drop(columns=["district_lat", "district_lon"])
    _new_cols = [c for c in _nf.columns if c != "district_ar"]
    df = df.merge(_nf, on="district_ar", how="left")
    FEATURES = FEATURES + _new_cols
    print(f"  v13b: +{len(_new_cols)} new district features")

# Only keep columns that exist
feat_cols = [f for f in FEATURES if f in df.columns]
# Licence check (2026-12-18): what Riyadh loses without the RCRC open-data files (metro stations/lines, bus stops,
# traffic intersections, commercial services, air-quality stations, entertainment venues) and the connectivity
# score built from them. The airport and other hubs are fixed coordinates, not RCRC files; OSM POIs stay.
_RCRC = {"metro_stations_1km", "nearest_metro_line_num", "nearest_metro_type_cd", "dist_metro_line1_m",
         "dist_bus_m", "log_dist_bus_m", "brt_stops_500m",
         "dist_major_intersection_m", "log_dist_intersection_m", "intersections_1km", "intersections_500m",
         "commercial_count_1km", "commercial_density_score", "district_commercial_count", "district_commercial_mix",
         "hypermarket_count_1km", "supermarket_count_1km", "bank_count_1km", "restaurant_count_1km",
         "hotel_count_1km", "gas_station_count_1km",
         "no2_nearest_mean", "so2_nearest_mean", "pm10_nearest_mean", "o3_nearest_mean", "dist_air_station_m",
         "air_quality_score",
         "dist_metro_m", "log_dist_metro_m", "metro_500m", "metro_1km", "nearest_metro_line", "bus_stops_500m",
         "dist_entertain_m", "log_dist_entertain_m", "entertain_count_500m", "riyadh_connectivity_score"}
if "norcrc" in EXP:
    feat_cols = [f for f in feat_cols if f not in _RCRC]
    print(f"  norcrc: {len(feat_cols)} features (RCRC-derived dropped)")
missing = set(FEATURES) - set(feat_cols)
if missing:
    print(f"  WARNING: {len(missing)} feature(s) not in CSV: {sorted(missing)}")
print(f"  Using {len(feat_cols)} features")

# Log-transform target
df["log_price"] = np.log1p(df[TARGET])

# ── Train / holdout split (time-based) ────────────────────────────────────────

all_qids = sorted(df["quarter_id"].unique())
# v14: trains on 2018-2025, holds out 2026 Q1-Q4 (v13 used 20251).
cutoff_qid = _CUT

# Deterministic row order: the polars group_by above returns groups in arbitrary order, which
# reshuffled the GroupKFold folds and the training order on every run (MedAPE 15.8–16.7% on
# identical rows and settings; ledger L-11).
df = df.sort_values(["quarter_id", "district_ar", "is_apartment", "is_villa", "is_residential_plot",
                     "is_building"], kind="mergesort").reset_index(drop=True)

work_mask = df["quarter_id"] < cutoff_qid
if os.environ.get("DUMP_DF"):
    df.to_pickle(MDIR / "df.pkl")
work = df[work_mask].copy()
hold = df[~work_mask].copy()
print(f"  Work set: {len(work)} rows (quarter_id < {cutoff_qid})")
print(f"  Holdout:  {len(hold)} rows (quarter_id >= {cutoff_qid})")

X_work = work[feat_cols].fillna(0).values.astype(np.float32)
y_work = work["log_price"].values
groups = work[GROUP_COL].values

X_hold = hold[feat_cols].fillna(0).values.astype(np.float32)
y_hold = hold["log_price"].values

# ── 5-fold Spatial GroupKFold cross-validation ────────────────────────────────

N_FOLDS = 5
gkf = GroupKFold(n_splits=N_FOLDS)

oof_xgb = np.zeros(len(work))
oof_lgb = np.zeros(len(work))
oof_cat = np.zeros(len(work))

xgb_models, lgb_models, cat_models = [], [], []
honest_xgb, honest_lgb, honest_cat = np.zeros(len(work)), np.zeros(len(work)), np.zeros(len(work))

print(f"\nRunning {N_FOLDS}-fold Spatial GroupKFold CV...")
# cvfix (2026-12-21): the district features below are target statistics computed once on the whole work set
# (scripts/data_riyadh/riyadh_feature_engineering.py), so a validation district carried its own price mean into
# its fold (OOF 8.7% vs holdout 15.6%). With cvfix each fold model also predicts its validation rows as a district
# absent from the training fold gets them in that script: train-fold median (aggregates) or train-fold mean log1p
# price (encodings). Lags stay (earlier quarters only). Report only: the leaky OOF still feeds the Ridge
# meta-learner, so the model is unchanged (feeding the honest OOF to the meta-learner broke the holdout: 31.8-39.6%).
_CV_TARGET_AGG = ["district_median_price_sqm", "district_price_vs_city_avg", "district_price_trend_slope",
                  "district_median_price_apt_sqm"]
_CV_TARGET_ENC = ["district_encoded", "district_type_encoded", "district_apt_encoded",
                  "district_recent_encoded", "district_apt_recent_encoded"]
_cv_price = work[TARGET].to_numpy(dtype=float)
# cvfixlag (report only, apartment-CV check 2026-12-21): also hide the validation district's own price history.
# Its lags become the city level of the same type and quarter (median of the training-fold districts' own lags,
# i.e. their previous-quarter prices), which is what a district with no history of its own would get.
# The time-adjusted plot price (EXP=timeadj) is the district's own earlier price too (audit 2026-12-21, L-44):
# hidden the same way, else the "no price history" CV of the plots model still sees the district's history.
_CV_LAG = ["district_lag1q_median_psqm", "district_lag2q_median_psqm", "district_lag_momentum",
           "district_type_lag1q_psqm", "district_type_lag2q_psqm", "district_lag1q_std_psqm",
           "log_ta_timeadj_psqm", "ta_stale", "ta_log_ratio", "ta_stale_x_ratio", "ta_mom", "ta_yoy", "ta_last_n"]
_cv_t = np.select([work["is_apartment"] == 1, work["is_residential_plot"] == 1, work["is_villa"] == 1],
                  ["apt", "plot", "villa"], "bldg")
_cv_tq = np.char.add(np.char.add(_cv_t.astype(str), "|"), work["quarter_id"].astype(int).astype(str).to_numpy().astype(str))


def _cv_unseen(X_va, tr_idx, va_idx=None):
    X_va = X_va.copy()
    if "cvfixlag" in EXP and va_idx is not None:
        for c in _CV_LAG:
            if c not in feat_cols:
                continue
            j = feat_cols.index(c)
            col = pd.Series(X_work[tr_idx, j])
            by_tq = col.groupby(_cv_tq[tr_idx]).median()
            by_t = col.groupby(_cv_t[tr_idx]).median()
            X_va[:, j] = [by_tq.get(k, by_t.get(t, col.median())) for k, t in zip(_cv_tq[va_idx], _cv_t[va_idx])]
    for c in _CV_TARGET_AGG:
        if c in feat_cols:
            X_va[:, feat_cols.index(c)] = np.median(X_work[tr_idx, feat_cols.index(c)])
    g = float(np.log1p(_cv_price[tr_idx]).mean())
    for c in _CV_TARGET_ENC:
        if c in feat_cols:
            X_va[:, feat_cols.index(c)] = g
    return X_va


for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_work, y_work, groups)):
    X_tr, X_va = X_work[tr_idx], X_work[va_idx]
    y_tr, y_va = y_work[tr_idx], y_work[va_idx]
    print(f"  Fold {fold+1}: train={len(tr_idx)} val={len(va_idx)}", end=" ", flush=True)

    # XGBoost
    m_xgb = xgb.XGBRegressor(**XGB_PARAMS)
    m_xgb.fit(X_tr, y_tr,
               eval_set=[(X_va, y_va)],
               verbose=False)
    oof_xgb[va_idx] = m_xgb.predict(X_va)
    xgb_models.append(m_xgb)

    # LightGBM
    m_lgb = lgb.LGBMRegressor(**LGB_PARAMS)
    m_lgb.fit(X_tr, y_tr,
              eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)])
    oof_lgb[va_idx] = m_lgb.predict(X_va)
    lgb_models.append(m_lgb)

    # CatBoost
    m_cat = cb.CatBoostRegressor(**CAT_PARAMS)
    m_cat.fit(X_tr, y_tr,
              eval_set=[(X_va, y_va)],
              early_stopping_rounds=50)
    oof_cat[va_idx] = m_cat.predict(X_va)
    cat_models.append(m_cat)

    if "cvfix" in EXP:
        _X_un = _cv_unseen(X_va, tr_idx, va_idx)
        for _o, _m in ((honest_xgb, m_xgb), (honest_lgb, m_lgb), (honest_cat, m_cat)):
            _o[va_idx] = _m.predict(_X_un)

    fold_medape = medape(y_va, oof_xgb[va_idx])
    print(f"| XGB MedAPE={fold_medape:.1f}%")

# OOF evaluation
oof_stack = np.column_stack([oof_xgb, oof_lgb, oof_cat])
oof_r2 = r2_score(y_work, oof_stack.mean(axis=1))
oof_medape = medape(y_work, oof_stack.mean(axis=1))
print(f"\nOOF (ensemble mean): R²={oof_r2:.4f} | MedAPE={oof_medape:.2f}%")

# ── Ridge meta-learner ────────────────────────────────────────────────────────

print("Training Ridge meta-learner...")
meta = Ridge(alpha=1.0)
meta.fit(oof_stack, y_work)
oof_meta = meta.predict(oof_stack)
oof_meta_r2 = r2_score(y_work, oof_meta)
oof_meta_medape = medape(y_work, oof_meta)
print(f"OOF meta: R²={oof_meta_r2:.4f} | MedAPE={oof_meta_medape:.2f}%")
cv_honest = None
if "cvfix" in EXP:
    _hs = np.column_stack([honest_xgb, honest_lgb, honest_cat])
    _hm = meta.predict(_hs)
    cv_honest = {"oof_r2": round(float(r2_score(y_work, _hm)), 4), "oof_medape_pct": round(float(medape(y_work, _hm)), 2),
                 "oof_ens_r2": round(float(r2_score(y_work, _hs.mean(axis=1))), 4),
                 "oof_ens_medape_pct": round(float(medape(y_work, _hs.mean(axis=1))), 2),
                 "method": "5-fold GroupKFold by district; validation rows get train-fold district target stats "
                           "(as an unseen district); same fold models and meta-learner (report only)"}
    print(f"OOF honest (cvfix, district target stats from the training fold only): meta R²={cv_honest['oof_r2']:.4f} "
          f"| MedAPE={cv_honest['oof_medape_pct']:.2f}%  (ensemble mean {cv_honest['oof_ens_medape_pct']:.2f}%)")

# Per-row OOF prediction dump — error-analysis / calibration artifact
_oof_dump = work[["district_ar", "quarter_id", "is_apartment", "is_villa",
                  "is_residential_plot", "is_building", "deed_counts"]].copy()
_oof_dump["y_true_psqm"] = np.expm1(y_work)
_oof_dump["y_pred_psqm"] = np.expm1(oof_meta)
if cv_honest:                                            # cvfix: unseen-district prediction per row (hybrid CV)
    _oof_dump["y_pred_honest_psqm"] = np.expm1(_hm)
_oof_dump["ape_pct"] = (np.abs(_oof_dump["y_true_psqm"] - _oof_dump["y_pred_psqm"])
                        / _oof_dump["y_true_psqm"] * 100)
_oof_dump_path = MDIR / "oof_preds_riyadh.csv"
_oof_dump.to_csv(_oof_dump_path, index=False, encoding="utf-8-sig")
print(f"OOF predictions dumped: {_oof_dump_path} ({len(_oof_dump)} rows)")

# ── Retrain final models on full work set ─────────────────────────────────────

print("\nRetraining final models on full work set...")
final_xgb = xgb.XGBRegressor(**XGB_PARAMS)
final_xgb.fit(X_work, y_work, verbose=False)

final_lgb = lgb.LGBMRegressor(**LGB_PARAMS)
final_lgb.fit(X_work, y_work, callbacks=[lgb.log_evaluation(period=-1)])

final_cat = cb.CatBoostRegressor(**CAT_PARAMS)
final_cat.fit(X_work, y_work)

# ── Holdout evaluation ────────────────────────────────────────────────────────

print("\nEvaluating on holdout set...")
hold_preds = np.column_stack([
    final_xgb.predict(X_hold),
    final_lgb.predict(X_hold),
    final_cat.predict(X_hold),
])
hold_meta_preds = meta.predict(hold_preds)

hold_r2     = r2_score(y_hold, hold_meta_preds)
hold_medape = medape(y_hold, hold_meta_preds)
hold_mae    = mae_sar(y_hold, hold_meta_preds)

print(f"  Holdout R²:     {hold_r2:.4f}")
print(f"  Holdout MedAPE: {hold_medape:.2f}%")
print(f"  Holdout MAE:    {hold_mae:,.0f} SAR/sqm")

# Per-type metrics
_seg_by_type = {}
for ptype in ["apartment", "villa", "residential_plot", "building"]:
    mask_col = f"is_{ptype}"
    if mask_col in hold.columns:
        hmask = hold[mask_col].values.astype(bool)
        if hmask.sum() >= 10:
            t_r2     = r2_score(y_hold[hmask], hold_meta_preds[hmask])
            t_medape = medape(y_hold[hmask], hold_meta_preds[hmask])
            print(f"  [{ptype:>18}] R²={t_r2:.4f} | MedAPE={t_medape:.2f}% | n={hmask.sum()}")
            _seg_by_type[ptype] = {"r2": round(t_r2, 4), "medape": round(t_medape, 2), "n": int(hmask.sum())}

# Per-row holdout prediction dump — error-analysis artifact
_dump = hold[["district_ar", "quarter_id", "is_apartment", "is_villa",
              "is_residential_plot", "is_building", "deed_counts"]].copy()
_dump["y_true_psqm"] = np.expm1(y_hold)
_dump["y_pred_psqm"] = np.expm1(hold_meta_preds)
_dump["ape_pct"] = (np.abs(_dump["y_true_psqm"] - _dump["y_pred_psqm"])
                    / _dump["y_true_psqm"] * 100)
_dump_path = MDIR / "holdout_preds_riyadh.csv"
_dump.to_csv(_dump_path, index=False, encoding="utf-8-sig")
print(f"  Holdout predictions dumped: {_dump_path} ({len(_dump)} rows)")

# ── v13: score the LIVE v12 model on the very same holdout rows ───────────────
_live = pickle.load(open(BASE / "models" / "riyadh_stack.pkl", "rb"))
_live_feats = json.load(open(BASE / "models" / "riyadh_meta.json"))["feature_names"]
_Xl = hold.reindex(columns=_live_feats).fillna(0).values.astype(np.float32)
_lp = _live["meta"].predict(np.column_stack([_live["xgb"].predict(_Xl), _live["lgb"].predict(_Xl), _live["cat"].predict(_Xl)]))
_cmp = {"variant": VARIANT, "holdout_rows": int(len(hold)), "work_rows": int(len(work)),
        "holdout_quarters": sorted(int(q) for q in hold["quarter_id"].unique()), "n_features": len(feat_cols),
        "candidate": {"r2": round(hold_r2, 4), "medape": round(hold_medape, 2), "mae": round(float(hold_mae), 1)},
        "live_same_rows": {"r2": round(r2_score(y_hold, _lp), 4), "medape": round(medape(y_hold, _lp), 2),
                               "mae": round(float(mae_sar(y_hold, _lp)), 1)},
        "candidate_by_type": _seg_by_type}
for _pt in ["apartment", "villa", "residential_plot", "building"]:
    _m = hold[f"is_{_pt}"].values.astype(bool)
    if _m.sum() >= 10:
        _cmp.setdefault("live_by_type", {})[_pt] = {"r2": round(r2_score(y_hold[_m], _lp[_m]), 4),
                                                        "medape": round(medape(y_hold[_m], _lp[_m]), 2)}
json.dump(_cmp, open(MDIR / "comparison.json", "w"), indent=2)
print("\n=== v14 candidate vs LIVE model (v13) on identical holdout ===")
print(json.dumps(_cmp, indent=2))

# ── Save models ───────────────────────────────────────────────────────────────

print("\nSaving models...")
# ── Build district lag lookup for prediction-time use ──────────────────────
# Use most recent available quarter as lag1, one before as lag2.
_recent_qids = sorted(df["quarter_id"].unique())[-4:]  # last 4 available quarters
_lkp = {}
for dist in df["district_ar"].unique():
    _ddf = _dist_qmed[_dist_qmed["district_ar"] == dist].sort_values("quarter_id")
    if len(_ddf) < 2:
        continue
    lag1_val = float(_ddf.iloc[-1]["_dq_med"])
    lag2_val = float(_ddf.iloc[-2]["_dq_med"]) if len(_ddf) >= 2 else lag1_val
    _lkp[dist] = {
        "lag1": lag1_val,
        "lag2": lag2_val,
        "momentum": lag1_val - lag2_val,
    }
city_lag1 = float(_dist_qmed.groupby("quarter_id")["_dq_med"].median().iloc[-1])
city_lag2 = float(_dist_qmed.groupby("quarter_id")["_dq_med"].median().iloc[-2])
print(f"  Lag lookup: {len(_lkp)} districts | city lag1={city_lag1:.0f} lag2={city_lag2:.0f}")

stack_path = MDIR / "riyadh_stack.pkl"
with open(stack_path, "wb") as f:
    pickle.dump({
        "xgb": final_xgb,
        "lgb": final_lgb,
        "cat": final_cat,
        "meta": meta,
        "district_lag_map":  _lkp,
        "city_lag1_median":  city_lag1,
        "city_lag2_median":  city_lag2,
    }, f, protocol=5)
print(f"  Saved: {stack_path}")

# Update riyadh_meta.json
meta_path = MDIR / "riyadh_meta.json"
if meta_path.exists():
    with open(meta_path) as f:
        meta_dict = json.load(f)
else:
    meta_dict = {}

meta_dict.update({
    "feature_names": feat_cols,
    "n_features": len(feat_cols),
    "holdout_r2": round(hold_r2, 4),
    "holdout_medape_pct": round(hold_medape, 2),
    "holdout_mae_sar_sqm": round(hold_mae, 2),
    "oof_r2": round(oof_meta_r2, 4),
    "oof_medape_pct": round(oof_meta_medape, 2),
    **({"cv_honest": cv_honest} if cv_honest else {}),
    "model_version": os.environ.get("MODEL_VERSION", "riyadh_v14"),
    "n_folds": N_FOLDS,
    "train_rows": len(work),
    "holdout_rows": len(hold),
    "holdout_cutoff_quarter_id": int(cutoff_qid),
    "meta_coefficients": meta.coef_.tolist(),
    "meta_intercept": float(meta.intercept_),
    "target": "log1p(sale_price_sar_sqm)",
    "y_unit": "SAR/sqm",
    "segment_by_type": _seg_by_type,
})

# v18 serving fixes (audit 2026-12-17, findings 3-5): serve what training had.
# district_type_encoded: one value per district x type (the feature table's value; gap-fill rows copied from
# another type are outvoted); the app used to serve the district's median over all types.
_t_enc = np.select([df.is_apartment == 1, df.is_villa == 1, df.is_residential_plot == 1], ["apt", "villa", "plot"], "bldg")
meta_dict["district_type_encoded_map"] = {
    f"{d}|{t}": round(float(v), 6) for (d, t), v in
    df.assign(_t=_t_enc).groupby(["district_ar", "_t"]).district_type_encoded.agg(lambda x: x.round(6).mode().iloc[0]).items()
    if pd.notna(v)}
meta_dict["serve_typed_encoding"] = "typedtmpl" in EXP
if "reifix" in EXP:
    # clean GASTAT Index series; serving takes the latest published quarter strictly before the request's quarter
    meta_dict["rei_clean"] = {"quarters": [int(q) for q in _qs], "total": [float(x) for x in _tot],
                              "apartment": [float(x) for x in _apt]}
else:
    meta_dict.pop("rei_clean", None)

# Save rei_type_idx lookup for inference (most recent quarter per type)
try:
    _rei_latest_qid = sorted(_rei_pivot.index)[-1]
    meta_dict["rei_type_idx_latest"] = {
        pt: float(_rei_pivot.loc[_rei_latest_qid, pt])
        for pt in _rei_pivot.columns
        if not pd.isna(_rei_pivot.loc[_rei_latest_qid, pt])
    }
    meta_dict["rei_type_idx_lookup"] = {
        str(qid): {pt: float(val) for pt, val in row.items() if not pd.isna(val)}
        for qid, row in _rei_pivot.iterrows()
    }
    print(f"  rei_type_idx_lookup: {len(_rei_pivot)} quarters | latest={_rei_latest_qid}")
except NameError:
    pass

# v10: save metro district lookup for inference
try:
    meta_dict["metro_district_lookup"] = {
        d: {"dist_metro_m": round(v[0], 1), "nearest_metro_line": v[1], "bus_stops_500m": v[2]}
        for d, v in _dist_metro.items()
    }
    print(f"  metro_district_lookup: {len(_dist_metro)} districts saved to meta.json")
except NameError:
    pass

with open(meta_path, "w") as f:
    json.dump(meta_dict, f, indent=2)
print(f"  Updated: {meta_path}")

print("\n" + "=" * 60)
print("THAMAN Riyadh v12 — Training complete")
print(f"  OOF  R²={oof_meta_r2:.4f}  MedAPE={oof_meta_medape:.2f}%")
print(f"  Hold R²={hold_r2:.4f}  MedAPE={hold_medape:.2f}%  MAE={hold_mae:,.0f} SAR/sqm")
print(f"  vs v10: ΔR²={hold_r2-0.7634:+.4f}  ΔMedAPE={18.45-hold_medape:+.2f}pp")
print("=" * 60)
