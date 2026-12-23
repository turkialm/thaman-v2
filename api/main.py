"""
THAMAN Property Valuation API  (v22 — 134 features)
==============================
FastAPI backend for the THAMAN AI-powered PropTech system.

Endpoints:
  GET  /             → redirect to map UI
  GET  /api          → API info
  GET  /health       → health check
  GET  /bldgclasses  → valid building class codes
  POST /predict      → property price prediction + SHAP drivers
  POST /batch        → batch prediction for multiple properties

Usage:
  cd thaman-app
  uvicorn api.main:app --reload --port 8000

Then open: http://localhost:8000/docs
"""

import sys
import os
import json
import math
import time
import asyncio
import datetime
import hashlib
import logging
import re
from collections import OrderedDict

import joblib
import numpy as np
import polars as pl
import httpx as _httpx
from scipy.spatial import cKDTree as _cKDTree
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError

from api.guards import BodyLimit, RateLimit
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles

# ── Path setup ────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from models.scorer import ThamanScorer
from api.spatial import SpatialLookup, RiyadhSpatialLookup
from api.models import (
    PredictRequest, FeatureDriver,
    BOROUGH_NAMES, BLDGCLASS_DESCRIPTIONS,
    RiyadhPredictRequest, RiyadhPredictResponse,
)


# ── Global state ──────────────────────────────────────────────────────
_scorer:      ThamanScorer  | None = None
_spatial:     SpatialLookup | None = None
_nearby_df                         = None   # pl.DataFrame — runtime sales lookup
_nearby_tree                       = None   # scipy cKDTree for nearby queries
_nta_geojson_cache: str | None     = None   # pre-built NTA choropleth GeoJSON
_riyadh_spatial: RiyadhSpatialLookup | None = None
_district_geojson_cache: str | None = None  # pre-built Riyadh district GeoJSON
_nyc_heatmap_cache: str | None      = None  # pre-built NYC NTA sales heatmap JSON
_mta_tree                          = None   # KDTree for MTA station nearest-neighbor
_mta_feats: dict                   = {}     # arrays: is_cbd, route_count, is_ada

# ── Pre-baked sales tile cache (5km × 5km grid, built at startup) ─────
_TILE_DEG   = 0.05                          # ~5.5 km per tile
_NYC_MIN_LAT, _NYC_MIN_LON = 40.45, -74.30
_sales_tiles: dict = {}                     # (tx,ty) → list[dict]

# ── Comps cache (zip_code → (result_dict, unix_timestamp)) ────────────
_log = logging.getLogger("thaman")


# Links the app writes (sitemap, /api) use this base, not the request's Host header, which a client sets freely.
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "https://turki-almurahhem-thaman.hf.space").rstrip("/")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "testserver"}


def _public_base(request: Request) -> str:
    """The public base URL; a local run (localhost) keeps its own so local links still work."""
    host = (request.url.hostname or "").lower()
    return str(request.base_url).rstrip("/") if host in _LOCAL_HOSTS else PUBLIC_BASE_URL


def _public_error(e: Exception) -> str:
    """What a client may see of a failed batch row: an HTTP error's own message, else a generic one (the details
    go to the server log, never to the client)."""
    if isinstance(e, HTTPException):
        return str(e.detail)
    _log.error("batch row failed: %s: %s", type(e).__name__, e)
    return "prediction failed"


_comps_cache: "OrderedDict[str, tuple[dict, float]]" = OrderedDict()
_COMPS_TTL   = 86_400   # 24 h
_DOF_TIMEOUT = 25       # NYC Open Data (usep-8jbt) routinely takes 8-12 s per query
_zip_cache: "OrderedDict[tuple[float, float], str]" = OrderedDict()   # rounded (lat, lon) -> zip; saves a Nominatim call
_CACHE_MAX = 4_096      # entries per cache: least recently stored dropped first (memory stays bounded)
_ZIP_RE = re.compile(r"^(\d{5})(?:-\d{4})?$")   # a US ZIP (or ZIP+4); anything else never reaches the SoQL query
NYC_BOUNDS = (40.4, 40.95, -74.3, -73.7)  # same box as PredictRequest


def _cache_put(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > _CACHE_MAX:
        cache.popitem(last=False)

_v11_zip_fallbacks: dict = {}   # pre-computed fallback medians by col (ZIP features)
_v11_nta_fallbacks: dict = {}   # pre-computed fallback medians by col (NTA features)

_integrity: dict = {"checked": False, "ok": None, "missing_files": [], "issues": []}

# ── Asking-price spread tables ────────────────────────────────────────
_nyc_spreads:    dict = {}      # borough_name → {redfin_median_psqm, spread_pct, …}
_nyc_spread_global:    float = 14.4
_nta_etag:      str = ""        # MD5 of NTA GeoJSON for 304 support
_district_etag: str = ""        # MD5 of district GeoJSON for 304 support

_NEARBY_COLS = [
    "latitude", "longitude", "sale_price", "address",
    "bldgclass", "gross_square_feet", "building_age", "sale_date",
    "ntacode",   # needed for NTA lookup at inference
    "zip_code",  # needed for v11 HPD/DOB ZIP-level feature lookup
    "bbl",       # needed for v21 building-level price history
]
# Lot-level PLUTO attributes reused for a request at the same lot (see _nyc_lot_attributes)
_NEARBY_LOT_COLS = ["land_square_feet", "assesstot", "assessland", "builtfar", "residfar", "commfar", "facilfar"]


def _build_nta_geojson() -> str:
    """Build NTA boundary GeoJSON enriched with per-NTA statistics from features CSV.
    Prefers simplified geometry (436 KB) over raw (4.4 MB) for frontend performance."""
    # Prefer simplified version (10× smaller, visually identical at choropleth zoom)
    simplified_path = os.path.join(BASE, "data", "processed", "nta_simplified.geojson")
    raw_path        = os.path.join(BASE, "data", "raw",       "nta_boundaries.geojson")
    geojson_path    = simplified_path if os.path.exists(simplified_path) else raw_path
    if not os.path.exists(geojson_path):
        return ""

    with open(geojson_path) as f:
        geojson = json.load(f)

    # Prefer precomputed per-NTA stats (git-tracked; built by scripts/data_nyc/build_nta_layer_stats.py).
    # The source feature CSVs are training-only and never ship to the Space.
    stats_path = os.path.join(BASE, "data", "processed", "nta_layer_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
    else:
        stats = _compute_nta_stats()

    # Merge stats into GeoJSON feature properties
    # NYC Open Data NTA 2020 uses "nta2020" field; older exports use "ntacode"
    for feat in geojson.get("features", []):
        props = feat.get("properties", {})
        code = props.get("ntacode") or props.get("nta2020") or ""
        # Normalise: add "ntacode" key so frontend JS can reference it uniformly
        props["ntacode"] = code
        if code in stats:
            props.update(stats[code])

    return _compact_geojson(geojson)


def _compact_geojson(geojson: dict) -> str:
    """Map-layer payload: coordinates at 5 decimals (~1 m; sources carry up to 15), property floats at
    4 (display formats round further), compact separators, UTF-8 Arabic instead of \\u escapes.
    Same features and fields (ledger L-2)."""
    def _rnd(o, nd):
        if isinstance(o, float):
            return round(o, nd)
        if isinstance(o, list):
            return [_rnd(x, nd) for x in o]
        return o
    for feat in geojson.get("features", []):
        g = feat.get("geometry") or {}
        if "coordinates" in g:
            g["coordinates"] = _rnd(g["coordinates"], 5)
        feat["properties"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (feat.get("properties") or {}).items()}
    return json.dumps(geojson, separators=(",", ":"), ensure_ascii=False)


def _compute_nta_stats() -> dict[str, dict]:
    """Aggregate per-NTA median stats from the feature CSVs that exist locally.

    Every wanted column is taken from each file that has it; later (newer) files
    overwrite earlier ones, so the freshest snapshot wins.
    """
    wanted = [
        "median_income_nta", "crime_rate_nta", "noise_density_nta",
        "livability_complaint_rate", "price_appreciation",
        "tree_count_200m", "pm25_mean", "hpd_viol_rate_nta",
        "rat_density_nta", "heat_density_nta", "no2_mean",
        "dist_subway_m", "building_age", "airbnb_count_500m", "population_2020",
        "poi_restaurant_500m", "poi_cafe_500m", "poi_bar_500m",
        "poi_grocery_500m", "poi_gym_500m",
        "poi_atm_500m", "poi_urgent_care_500m", "poi_cinema_500m",
        "poi_library_500m", "poi_childcare_500m", "poi_beauty_500m", "poi_hotel_500m",
        "citibike_500m", "dist_citibike_m",
    ]
    proc = os.path.join(BASE, "data", "processed")
    stats: dict[str, dict] = {}
    for name in ["features.csv", "features_v3.csv", "features_v5.csv",
                 "features_v6.csv", "features_v7.csv"]:
        csv_path = os.path.join(proc, name)
        if not os.path.exists(csv_path):
            continue
        try:
            avail = pl.read_csv(csv_path, n_rows=0).columns
            if "ntacode" not in avail:
                continue
            cols = [c for c in wanted if c in avail]
            src  = ["ntacode"] + cols + [c for c in ("sale_price", "gross_square_feet")
                                         if c in avail]
            df = pl.read_csv(csv_path, columns=src, infer_schema_length=10000)
            exprs = [pl.col(c).cast(pl.Float64, strict=False) for c in cols]
            if "sale_price" in df.columns and "gross_square_feet" in df.columns:
                exprs.append(
                    (pl.col("sale_price").cast(pl.Float64, strict=False) /
                     pl.col("gross_square_feet").cast(pl.Float64, strict=False).clip(1))
                    .alias("price_psf"))
            if "poi_cafe_500m" in cols and "poi_bar_500m" in cols:
                exprs.append(
                    (pl.col("poi_cafe_500m").cast(pl.Float64, strict=False) +
                     pl.col("poi_bar_500m").cast(pl.Float64, strict=False))
                    .alias("poi_nightlife_500m"))
            df = df.select([pl.col("ntacode")] + exprs)
            agg_cols = [c for c in df.columns if c != "ntacode"]
            agg = df.group_by("ntacode").agg([pl.col(c).median() for c in agg_cols])
            for row in agg.iter_rows(named=True):
                code = row.pop("ntacode")
                if not code:
                    continue
                bucket = stats.setdefault(code, {})
                for col, val in row.items():
                    if val is not None:
                        bucket[col] = round(float(val), 4)
        except Exception as e:
            print(f"  NTA stats: skipped {name} — {e}")
    return stats


def _build_sales_tiles():
    """Pre-bake sales into a 5.5-km tile grid for O(1) map queries."""
    global _sales_tiles
    if _nearby_df is None:
        return
    cols = [c for c in ["latitude","longitude","sale_price","address",
                         "bldgclass","gross_square_feet","sale_date"]
            if c in _nearby_df.columns]
    df = (
        _nearby_df
        .filter(
            (pl.col("latitude")  >= _NYC_MIN_LAT) & (pl.col("latitude")  <= 40.95) &
            (pl.col("longitude") >= _NYC_MIN_LON) & (pl.col("longitude") <= -73.70)
        )
        .select(cols)
        .sort("sale_date", descending=True)
        .with_columns([
            ((pl.col("latitude")  - _NYC_MIN_LAT) / _TILE_DEG).cast(pl.Int32).alias("_ty"),
            ((pl.col("longitude") - _NYC_MIN_LON) / _TILE_DEG).cast(pl.Int32).alias("_tx"),
        ])
    )
    tiles: dict = {}
    for row in df.iter_rows(named=True):
        key = (int(row["_tx"]), int(row["_ty"]))
        bucket = tiles.setdefault(key, [])
        if len(bucket) < 30:
            bucket.append({
                "latitude":          round(float(row["latitude"]),  6),
                "longitude":         round(float(row["longitude"]), 6),
                "sale_price":        int(row.get("sale_price") or 0),
                "address":           str(row.get("address") or "")[:60],
                "bldgclass":         str(row.get("bldgclass") or ""),
                "gross_square_feet": int(row.get("gross_square_feet") or 0),
                "sale_date":         str(row.get("sale_date") or "")[:10],
            })
    _sales_tiles = tiles
    print(f"  Sales tiles: {len(tiles)} tiles pre-baked")


def _build_v11_fallbacks():
    """Pre-compute global median fallbacks for _lookup_v11_features (called once at startup)."""
    global _v11_zip_fallbacks, _v11_nta_fallbacks
    if _scorer is None:
        return
    meta = _scorer.meta
    zip_lookup = meta.get("v11_zip_lookup", {})
    nta_lookup = meta.get("v11_nta_lookup", {})
    _ZIP_COLS = ["hpd_class_b_viol_zip", "hpd_class_c_viol_zip",
                 "hpd_severity_score_zip", "dob_reno_permit_count", "dob_newbld_permit_count"]
    _NTA_COLS = ["rat_density_nta", "heat_density_nta"]
    for col in _ZIP_COLS:
        vals = [float(v[col]) for v in zip_lookup.values() if col in v]
        _v11_zip_fallbacks[col] = float(np.median(vals)) if vals else 0.0
    for col in _NTA_COLS:
        vals = [float(v[col]) for v in nta_lookup.values() if col in v]
        _v11_nta_fallbacks[col] = float(np.median(vals)) if vals else 0.0
    print(f"  v11 fallbacks: {len(_v11_zip_fallbacks)} ZIP cols, {len(_v11_nta_fallbacks)} NTA cols")


# ── Startup init helpers (run in parallel via asyncio.to_thread) ──────

def _startup_scorer():
    global _scorer
    _scorer = ThamanScorer()

def _startup_spatial():
    global _spatial
    try:
        _spatial = SpatialLookup()
    except Exception as e:
        print(f"  Spatial lookup: init failed — {e}")

def _startup_riyadh_spatial():
    global _riyadh_spatial
    try:
        _riyadh_spatial = RiyadhSpatialLookup()
    except Exception as e:
        print(f"  Riyadh spatial: init failed — {e}")

def _startup_nearby_df():
    global _nearby_df, _nearby_tree
    try:
        _nearby_path = os.path.join(BASE, "data", "processed", "features.csv")
        if not os.path.exists(_nearby_path):
            import glob as _glob
            candidates = sorted(_glob.glob(
                os.path.join(BASE, "data", "processed", "features_v*.csv")))
            if candidates:
                _nearby_path = candidates[-1]
        available = [c for c in _NEARBY_COLS + _NEARBY_LOT_COLS
                     if c in pl.read_csv(_nearby_path, n_rows=0).columns]
        _nearby_df = (
            pl.read_csv(_nearby_path, columns=available)
            .drop_nulls(subset=["latitude", "longitude", "sale_price"])
        )
        _nearby_tree = _cKDTree(_nearby_df.select(["latitude", "longitude"]).to_numpy())
        print(f"  Nearby index: {len(_nearby_df):,} sales loaded")
    except Exception as e:
        print(f"  [nearby] Could not load nearby index: {e}")

def _startup_nta_geojson():
    global _nta_geojson_cache, _nta_etag
    try:
        _nta_geojson_cache = _build_nta_geojson()
        if _nta_geojson_cache:
            _nta_etag = hashlib.md5(_nta_geojson_cache.encode()).hexdigest()[:16]
            print(f"  NTA layer: GeoJSON built ({len(_nta_geojson_cache)//1024} KB)")
        else:
            print("  NTA layer: nta_boundaries.geojson not found — /layers/nta unavailable")
    except Exception as e:
        print(f"  NTA layer: build failed — {e}")

_jeddah = None   # Jeddah Stack v1 (models/jeddah.py); None when its files are absent


def _startup_jeddah():
    global _jeddah
    try:
        from models.jeddah import JeddahModel
        _jeddah = JeddahModel()
        print(f"  Jeddah model: {_jeddah.version} ({len(_jeddah.props)} districts, data to {_jeddah.tables['data_quarter']})")
    except FileNotFoundError as e:
        print(f"  Jeddah model: not available — {e}")


def _startup_riyadh_stats():
    global _riyadh_stats_cache
    try:
        _riyadh_stats_cache = _build_riyadh_stats()
        if _riyadh_stats_cache:
            print(f"  Riyadh stats: cached ({_riyadh_stats_cache.get('overview',{}).get('total_rows',0):,} rows)")
    except Exception as e:
        print(f"  Riyadh stats: build failed — {e}")

def _startup_mta_tree():
    global _mta_tree, _mta_feats
    if _scorer is None:
        return
    try:
        from scipy.spatial import KDTree as _SciKDTree  # noqa: F811 — different tree variant
        _stations = _scorer.meta.get("mta_stations", [])
        if _stations:
            _slats = np.array([s["lat"] for s in _stations], dtype=np.float64)
            _slons = np.array([s["lon"] for s in _stations], dtype=np.float64)
            _mta_tree = _SciKDTree(np.column_stack([_slats, _slons]))
            _mta_feats = {
                "is_cbd":      np.array([s.get("is_cbd",      0) for s in _stations], dtype=np.int32),
                "route_count": np.array([s.get("route_count", 1) for s in _stations], dtype=np.int32),
                "is_ada":      np.array([s.get("is_ada",      0) for s in _stations], dtype=np.int32),
            }
            print(f"  MTA station index: {len(_stations)} complexes loaded")
        else:
            print("  MTA station index: not in meta.json (train v11 first)")
    except Exception as e:
        print(f"  [MTA] KDTree build failed: {e}")

def _startup_sales_tiles():
    if _nearby_df is None:
        return
    try:
        _build_sales_tiles()
    except Exception as e:
        print(f"  Sales tiles: build failed — {e}")

def _startup_district_geojson():
    global _district_geojson_cache, _district_etag
    if _riyadh_spatial is None:
        return
    try:
        _district_geojson_cache = _build_district_geojson(_riyadh_spatial)
        if _district_geojson_cache:
            _district_etag = hashlib.md5(_district_geojson_cache.encode()).hexdigest()[:16]
            print(f"  Riyadh district layer: {len(_district_geojson_cache)//1024} KB built")
    except Exception as e:
        print(f"  Riyadh district: build failed — {e}")

def _startup_nyc_heatmap():
    """Pre-build NYC NTA sales heatmap JSON — NTA centroids + recent transaction stats."""
    global _nyc_heatmap_cache
    try:
        import pandas as _pd, numpy as _np, json as _json

        sales_path = os.path.join(BASE, "data", "raw", "sales_geocoded.csv")
        nta_path   = os.path.join(BASE, "data", "raw", "nta_boundaries.geojson")
        if not os.path.exists(sales_path) or not os.path.exists(nta_path):
            print("  NYC heatmap: data files missing — skipping")
            return

        # Load sales, filter valid transactions, compute $/sqft
        df = _pd.read_csv(sales_path, low_memory=False,
                          usecols=["nta", "sale_price", "gross_square_feet", "sale_date",
                                   "building_class_category", "latitude", "longitude"])
        df = df[(df["sale_price"] > 10_000) & (df["gross_square_feet"] > 100)].copy()

        # NTA column is only populated for 2022-2024 rows; newer rows have lat/lon only.
        # Fill the gap with a point-in-polygon lookup against the NTA boundaries.
        with open(nta_path) as f:
            gj = _json.load(f)
        missing = df["nta"].isna() & df["latitude"].notna() & df["longitude"].notna()
        if missing.any():
            from shapely import STRtree, points
            from shapely.geometry import shape
            polys = [(shape(ft["geometry"]), ft["properties"].get("nta2020", ""))
                     for ft in gj["features"] if ft.get("geometry")]
            tree = STRtree([p for p, _ in polys])
            pts = points(df.loc[missing, "longitude"].to_numpy(),
                         df.loc[missing, "latitude"].to_numpy())
            pt_idx, poly_idx = tree.query(pts, predicate="within")
            codes = _np.full(len(pts), None, dtype=object)
            codes[pt_idx] = [polys[i][1] or None for i in poly_idx]
            df.loc[missing, "nta"] = codes
        df = df.dropna(subset=["nta"])
        df["psf"] = df["sale_price"] / df["gross_square_feet"]
        df["psf"] = df["psf"].clip(10, 10_000)

        # Parse quarters (2022 Q1 → 20221)
        df["sale_date"] = _pd.to_datetime(df["sale_date"], errors="coerce")
        df = df.dropna(subset=["sale_date"])
        df["quarter_id"] = df["sale_date"].dt.year * 10 + ((df["sale_date"].dt.month - 1) // 3 + 1)

        # Last 4 quarters among NTA-filled rows
        all_qids = sorted(df["quarter_id"].unique())
        recent_qids = all_qids[-4:] if len(all_qids) >= 4 else all_qids
        recent = df[df["quarter_id"].isin(recent_qids)]

        agg = recent.groupby("nta").agg(
            sale_count      = ("sale_price", "count"),
            median_psf      = ("psf", "median"),
            median_price    = ("sale_price", "median"),
            quarters_active = ("quarter_id", "nunique"),
        ).reset_index()
        agg = agg[agg["sale_count"] >= 3]

        # Compute NTA polygon centroids from GeoJSON (gj loaded above)

        def _poly_centroid(coords_list):
            """Flat mean of all ring vertices."""
            lons, lats = [], []
            for ring in coords_list:
                for pt in ring:
                    lons.append(pt[0])
                    lats.append(pt[1])
            return float(_np.mean(lats)), float(_np.mean(lons))

        nta_centroids = {}
        for feat in gj["features"]:
            code = feat["properties"].get("nta2020", "")
            if not code:
                continue
            geom = feat["geometry"]
            if geom["type"] == "Polygon":
                lat, lon = _poly_centroid(geom["coordinates"])
            elif geom["type"] == "MultiPolygon":
                all_lons, all_lats = [], []
                for poly in geom["coordinates"]:
                    lt, ln = _poly_centroid(poly)
                    all_lats.append(lt)
                    all_lons.append(ln)
                lat, lon = float(_np.mean(all_lats)), float(_np.mean(all_lons))
            else:
                continue
            name = feat["properties"].get("ntaname", code)
            nta_centroids[code] = {"lat": lat, "lon": lon, "name": name}

        merged = agg[agg["nta"].isin(nta_centroids)].copy()
        max_sales = float(merged["sale_count"].max()) or 1.0
        merged["activity_norm"] = (merged["sale_count"] / max_sales).round(4)

        # Quarter labels
        def _qid_label(qid):
            yr, q = divmod(int(qid), 10)
            return f"Q{q} {yr}"
        quarter_labels = [_qid_label(q) for q in recent_qids]

        records = []
        for _, row in merged.iterrows():
            ct = nta_centroids[row["nta"]]
            records.append({
                "nta":            row["nta"],
                "name":           ct["name"],
                "lat":            round(ct["lat"], 6),
                "lon":            round(ct["lon"], 6),
                "sale_count":     int(row["sale_count"]),
                "median_psf":     round(float(row["median_psf"]), 0),
                "median_price":   round(float(row["median_price"]) / 1e3, 1),  # $K (kept for API users)
                "median_price_usd": int(round(float(row["median_price"]))),
                "activity_norm":  float(row["activity_norm"]),
                "quarters_active": int(row["quarters_active"]),
            })

        payload = {
            "quarters": quarter_labels,
            "period":   f"{quarter_labels[0]}–{quarter_labels[-1]}" if quarter_labels else "",
            "ntas": records,
        }
        _nyc_heatmap_cache = _json.dumps(payload)
        print(f"  NYC heatmap: {len(records)} NTAs | {quarter_labels}")
    except Exception as e:
        print(f"  NYC heatmap: build failed — {e}")


def _startup_spread_tables():
    global _nyc_spreads, _nyc_spread_global
    try:
        _np = os.path.join(BASE, "data", "processed", "asking_price_spreads_nyc.json")
        with open(_np, encoding="utf-8") as f:
            _nd = json.load(f)
        _nyc_spread_global = _nd.get("global_spread_pct", 14.4)
        _nyc_spreads       = _nd.get("boroughs", {})
        print(f"  NYC spreads: {len(_nyc_spreads)} boroughs loaded")
    except Exception as e:
        print(f"  NYC spreads: load failed — {e}")


def _startup_v11_fallbacks():
    if _scorer is None:
        return
    _build_v11_fallbacks()


def _startup_integrity_check():
    """Guard against silent degradation: every hub-fetched file must exist and the
    feature lookups built from them must be non-empty. A missing file doesn't crash
    the API — predictions fall back to city-wide medians — so without this check the
    Space serves quietly degraded results (happened twice: features_riyadh.csv and
    overture_poi_buckets.npz)."""
    global _integrity
    missing, issues = [], []

    try:
        from download_models import FILES
        missing = [f for f in FILES if not os.path.exists(os.path.join(BASE, f))]
    except Exception as e:
        issues.append(f"could not import download_models.FILES: {e}")

    if _spatial is not None:
        poi_loaded = sum(1 for t in getattr(_spatial, "_poi_balltrees", {}).values() if t is not None)
        if poi_loaded == 0:
            issues.append("NYC POI BallTrees empty — all poi_* features will be zero")
    else:
        issues.append("NYC SpatialLookup not loaded")

    if _riyadh_spatial is not None:
        n_districts = len(getattr(_riyadh_spatial, "_district_stats", {}) or {})
        if n_districts == 0:
            issues.append("Riyadh district stats empty — /predict/riyadh will collapse to city-wide fallback")
    else:
        issues.append("Riyadh SpatialLookup not loaded")

    for f in missing:
        issues.append(f"missing data file: {f}")

    _integrity = {
        "checked": True,
        "ok": not issues,
        "missing_files": missing,
        "issues": issues,
    }
    if issues:
        print("!" * 60)
        print("INTEGRITY CHECK FAILED — API is serving DEGRADED predictions:")
        for msg in issues:
            print(f"  - {msg}")
        print("!" * 60)
    else:
        print(f"  Integrity check: OK ({len(FILES)} hub files present, POI + district stats loaded)")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + spatial data in parallel at startup (two dependency waves)."""
    print("=" * 60)
    print("THAMAN API — Starting up (v2) — parallel load")
    print("=" * 60)

    # Wave 1: fully independent tasks — run all in parallel
    await asyncio.gather(
        asyncio.to_thread(_startup_scorer),
        asyncio.to_thread(_startup_spatial),
        asyncio.to_thread(_startup_riyadh_spatial),
        asyncio.to_thread(_startup_nearby_df),
        asyncio.to_thread(_startup_nta_geojson),
        asyncio.to_thread(_startup_riyadh_stats),
        asyncio.to_thread(_startup_spread_tables),
        asyncio.to_thread(_startup_nyc_heatmap),
        asyncio.to_thread(_startup_jeddah),
    )

    # Wave 2: tasks that depend on Wave 1 results
    await asyncio.gather(
        asyncio.to_thread(_startup_mta_tree),
        asyncio.to_thread(_startup_sales_tiles),
        asyncio.to_thread(_startup_district_geojson),
        asyncio.to_thread(_startup_v11_fallbacks),
    )

    # Wave 3: integrity guard — needs everything above loaded
    _startup_integrity_check()

    print("=" * 60)
    print("THAMAN API — Ready at http://localhost:8000")
    print("Docs:        http://localhost:8000/docs")
    print("=" * 60)
    yield
    print("THAMAN API — Shutting down")


# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="THAMAN Property Valuation API",
    description=(
        "AI-powered NYC property price estimator. "
        "Combines structural attributes + Quality-of-Life indicators "
        "using GIS spatial lookups + XGBoost+LightGBM+CatBoost Stack (R²=0.6495, MedAPE=20.32%, "
        "134 features, spatial CV validated, luxury sub-model for Manhattan $3M+)."
    ),
    version="4.0.0",
    lifespan=lifespan,
)

# Innermost first: body cap and rate limit (api/guards.py) run inside CORS / gzip, so their 413 / 429 replies carry CORS headers
app.add_middleware(BodyLimit, max_bytes=1_000_000)
app.add_middleware(RateLimit)
app.add_middleware(GZipMiddleware, minimum_size=1_000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Browser security headers on every response. No X-Frame-Options: the HF Space page embeds the app
# in an iframe, so framing is limited with CSP frame-ancestors instead. No script-src policy yet
# (index.html / charts.html carry inline scripts); object-src/base-uri close the cheap injection paths.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(self), camera=(), microphone=(), payment=(), usb=()",
    "Strict-Transport-Security": "max-age=31536000",
    "Content-Security-Policy": ("frame-ancestors 'self' https://huggingface.co https://*.huggingface.co; "
                                "object-src 'none'; base-uri 'self'"),
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    return response


def _finite_json(x):
    """NaN / ±inf (not valid JSON) → their text, so a 422 can echo the input that was refused."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite_json(v) for v in x]
    return x


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    # FastAPI's own handler echoes the refused input; a raw NaN in the JSON body made that echo unencodable → 500 (L-51)
    return JSONResponse({"detail": _finite_json(jsonable_encoder(exc.errors()))}, status_code=422)


@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    # API paths return JSON; browser paths return 404.html
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        p = os.path.join(os.path.join(os.path.dirname(__file__), "..", "frontend"), "404.html")
        if os.path.exists(p):
            return FileResponse(p, status_code=404, media_type="text/html")
    return JSONResponse({"detail": "Not found"}, status_code=404)


# Serve the frontend at /ui  (index.html auto-served)
_FRONTEND_DIR = os.path.join(BASE, "frontend")
# One stylesheet for the main page (Phase 3): Leaflet's CDN sheet + 11 local sheets + the @import-ed
# font faces were 13 render-blocking round trips on mobile. Concatenated in index.html's order, font urls made absolute,
# rebuilt whenever a source file changes (no build step, cannot go stale).
_CSS_BUNDLE = ["vendor/leaflet/leaflet-1.9.4.css", "shared/fonts/fonts.css", "shared/tokens.css", "shared/base.css", "shared/components/logo.css",
               "shared/components/controls.css", "shared/components/layout.css", "shared/components/results.css",
               "shared/components/shap.css", "shared/components/feedback.css", "shared/components/search.css",
               "shared/components/map.css", "app/app.css"]
_css_cache: dict = {}


@app.get("/ui/app.bundle.css", include_in_schema=False)
def css_bundle(request: Request):
    import hashlib
    import re as _re
    paths = [os.path.join(_FRONTEND_DIR, f) for f in _CSS_BUNDLE]
    key = tuple(os.path.getmtime(p) for p in paths)
    if _css_cache.get("key") != key:
        parts = []
        for rel, p in zip(_CSS_BUNDLE, paths):
            with open(p, encoding="utf-8") as f:
                css = f.read()
            if rel.endswith("fonts.css"):
                css = _re.sub(r"url\(([\w.-]+\.woff2)\)", r"url(/ui/shared/fonts/\1)", css)
            css = _re.sub(r'@import url\("fonts/fonts\.css"\);[^\n]*\n', "", css)   # inlined above
            parts.append(f"/* {rel} */\n{css}")
        body = "\n".join(parts)
        _css_cache.update(key=key, body=body, etag=f'"{hashlib.sha1(body.encode()).hexdigest()[:16]}"')
    if request.headers.get("If-None-Match") == _css_cache["etag"]:
        return Response(status_code=304)
    return Response(_css_cache["body"], media_type="text/css",
                    headers={"ETag": _css_cache["etag"], "Cache-Control": "no-cache"})


if os.path.isdir(_FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")


# ── Urban gravity centres (same as training) ──────────────────────────
_GRAVITY = {
    "midtown_manhattan":  (40.7549, -73.9840),
    "downtown_manhattan": (40.7074, -74.0113),
    "downtown_brooklyn":  (40.6928, -73.9903),
    "long_island_city":   (40.7447, -73.9485),
}

# Distance columns that get log-transformed (must match train_v2.py order)
_DIST_COLS = [
    "dist_subway_m", "dist_school_m", "dist_park_m", "dist_hospital_m",
    "dist_bus_m", "dist_waterfront_m", "dist_bike_lane_m",
    "dist_elem_school_m", "dist_express_subway_m",
    "dist_commuter_rail_m",   # v15: LIRR/Metro-North/SIR
    "dist_citibike_m",        # v14: Citi Bike (also log-transformed)
]


# ── Helper ────────────────────────────────────────────────────────────

def _build_feature_row(req: PredictRequest, spatial_feats: dict) -> dict:
    """
    Merge spatial auto-features with user-provided property attributes.
    Returns a flat dict matching feature_names from meta.json (v22 — 134 features).
    """
    feat = dict(spatial_feats)          # start with spatial features
    bc   = req.bldgclass.upper().strip()

    # ── Core property attributes ──────────────────────────────────────
    feat.update({
        "latitude":          req.latitude,
        "longitude":         req.longitude,
        "borough":           req.borough,
        "building_age":      req.building_age,
        "numfloors":         req.numfloors,
        "gross_square_feet": req.gross_square_feet,
        "land_square_feet":  (req.land_square_feet if req.land_square_feet is not None
                              else req.gross_square_feet * 0.9),
        "residential_units": req.residential_units,
    })

    # ── Building type flags (infer from bldgclass if not provided) ────
    elevator_classes = {
        "D0","D1","D2","D3","D4","D5","D6","D7","D8","D9","DB",
        "R0","R1","R2","R3","R4","RR","RG","RH","RP","RS","RT","RW",
        "H1","H2","H3","H4","H7","H9","HB","HR",
    }
    elevator_prefixes = {"D", "H", "R"}
    feat["has_elevator"]   = (req.has_elevator   if req.has_elevator   is not None
                              else int(bc in elevator_classes or
                                       (len(bc) >= 1 and bc[0] in elevator_prefixes)))
    feat["is_condo"]       = (req.is_condo       if req.is_condo       is not None
                              else int(bc.startswith("R")))
    feat["is_multifamily"] = (req.is_multifamily if req.is_multifamily is not None
                              else int(bc.startswith("D")))
    feat["is_single_fam"]  = (req.is_single_fam  if req.is_single_fam  is not None
                              else int(bc.startswith("A")))
    feat["is_mixed_use"]   = (req.is_mixed_use   if req.is_mixed_use   is not None
                              else int(bc.startswith("S")))

    # ── FAR / Zoning ──────────────────────────────────────────────────
    if req.builtfar      is not None: feat["builtfar"]      = req.builtfar
    if req.residfar      is not None: feat["residfar"]      = req.residfar
    if req.commfar       is not None: feat["commfar"]       = req.commfar
    if req.facilfar      is not None: feat["facilfar"]      = req.facilfar
    if req.maxallwfar    is not None: feat["maxallwfar"]    = req.maxallwfar
    if req.far_utilization is not None:
        feat["far_utilization"] = req.far_utilization
    else:
        maf = float(feat.get("maxallwfar", 0) or 0)
        blt = float(feat.get("builtfar",   0) or 0)
        feat["far_utilization"] = min(blt / maf, 5.0) if maf > 0 else feat.get("far_utilization", 0.0)  # NTA median

    # ── ACRIS prior-sale data ─────────────────────────────────────────
    feat["prior_sale_price"]       = req.prior_sale_price
    feat["price_appreciation"]     = req.price_appreciation
    feat["years_since_prior_sale"] = req.years_since_prior_sale
    feat["has_prior_sale"]         = req.has_prior_sale or 0
    feat["is_flip"]                = req.is_flip or 0

    # ── Renovation ────────────────────────────────────────────────────
    feat["renovated_since_2018"]   = req.renovated_since_2018   or 0
    # training (nyc_feature_engineering.py step 10): no permit → years since build
    feat["years_since_renovation"] = (req.years_since_renovation if req.years_since_renovation is not None
                                      else float(req.building_age))

    # ── Time features — v2 uses cyclical month encoding ───────────────
    now   = datetime.datetime.now()
    year  = req.sale_year  or now.year
    month = req.sale_month or now.month
    feat["sale_year"]      = year
    feat["sale_month_sin"] = float(np.sin(2.0 * np.pi * month / 12.0))
    feat["sale_month_cos"] = float(np.cos(2.0 * np.pi * month / 12.0))
    # Note: raw sale_month is NOT in v2 feature_names — do not add it

    # ── v2 NEW FEATURES ───────────────────────────────────────────────

    # 1. Log-transformed distances (9 features)
    for dist_col in _DIST_COLS:
        val = float(feat.get(dist_col, 0) or 0)
        feat[f"log_{dist_col}"] = float(np.log1p(max(val, 0.0)))

    # 2. Urban gravity distances (4 features)
    lat, lon = req.latitude, req.longitude
    for name, (clat, clon) in _GRAVITY.items():
        feat[f"dist_{name}_m"] = float(
            np.sqrt((lat - clat) ** 2 + (lon - clon) ** 2) * 111_000.0
        )

    # 3. Manhattan flag + crime interactions
    is_manhattan = int(req.borough == 1)
    crime_rate   = float(feat.get("crime_rate_nta", 0.0) or 0.0)
    feat["is_manhattan"]          = is_manhattan
    feat["crime_x_manhattan"]     = crime_rate * is_manhattan
    feat["crime_x_non_manhattan"] = crime_rate * (1 - is_manhattan)

    # 4. Walk-score proxy (uses saved MinMaxScaler params from meta.json)
    eps = 1e-9
    raw_comps = {
        "transit":   1.0 / max(float(feat.get("dist_subway_m",    500) or 500), eps),
        "bus":       1.0 / max(float(feat.get("dist_bus_m",       200) or 200), eps),
        "amenities": float(feat.get("poi_count_500m", 50) or 0),
        "bike":      1.0 / max(float(feat.get("dist_bike_lane_m", 300) or 300), eps),
        "park":      1.0 / max(float(feat.get("dist_park_m",      200) or 200), eps),
    }
    ws_params = _scorer.meta.get("walk_score_scaler", {})
    walk_weights = {"transit": 0.35, "bus": 0.15, "amenities": 0.30, "bike": 0.10, "park": 0.10}
    walk_score   = 0.0
    for comp, wt in walk_weights.items():
        v = raw_comps[comp]
        if comp in ws_params:
            d_min  = ws_params[comp]["data_min"]
            scale  = ws_params[comp]["scale"]
            normed = float(np.clip((v - d_min) * scale, 0.0, 1.0))
        else:
            # Fallback if scaler not yet saved (should not happen after train_stack)
            normed = float(np.clip(v / max(abs(v) * 2 + eps, eps), 0.0, 1.0))
        walk_score += wt * normed
    feat["walk_score_proxy"] = float(np.clip(walk_score * 100.0, 0.0, 100.0))

    # 5. Target-encoded bldgclass and borough×bldgclass
    bldg_means  = _scorer.meta["bldgclass_means"]
    bb_means    = _scorer.meta["borough_bldg_means"]
    global_mean = _scorer.meta["global_mean_log"]
    bb_key      = f"{req.borough}_{bc[0]}" if bc else f"{req.borough}_"

    feat["bldgclass_encoded"]    = float(bldg_means.get(bc, global_mean))
    feat["borough_bldg_encoded"] = float(bb_means.get(bb_key, global_mean))

    _nyc_lot_attributes(feat, req)
    _nyc_derived_features(feat)
    return feat


def _nyc_lot_attributes(feat: dict, req: PredictRequest, max_m: float = 25.0) -> None:
    """Lot-level PLUTO attributes (land area, assessed values, FAR) from the nearest recorded sale
    within max_m (same or adjacent lot). Training rows carry these from PLUTO; serving had 0 or a
    0.9 x floor-area guess. User-supplied values win."""
    if _nearby_df is None or _nearby_tree is None or not _NEARBY_LOT_COLS:
        return
    d, i = _nearby_tree.query([req.latitude, req.longitude], k=1)
    if float(d) * 111_000.0 > max_m:
        return
    row = _nearby_df.row(int(i), named=True)
    for col in _NEARBY_LOT_COLS:
        if getattr(req, col, None) is not None:
            continue
        v = row.get(col)
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and float(v) > 0:
            feat[col] = float(v)
    maf = float(feat.get("maxallwfar", 0) or 0)
    if req.far_utilization is None and maf > 0:
        feat["far_utilization"] = min(float(feat.get("builtfar", 0) or 0) / maf, 5.0)


def _nyc_derived_features(feat: dict) -> None:
    """v5/v6 engineered features, same formulas as training/train_nyc_stack.py (lines ~296-320).
    They were never computed at serving, so the model saw 0 for all of them."""
    g   = max(float(feat.get("gross_square_feet") or 0), 1.0)
    fl  = max(float(feat.get("numfloors") or 0), 1.0)
    lnd = max(float(feat.get("land_square_feet") or 0), 1.0)
    feat["sqft_per_floor"]    = g / fl
    feat["income_over_crime"] = float(feat.get("median_income_nta") or 0) / (float(feat.get("crime_rate_nta") or 0) + 1.0)
    feat["density_index"]     = float(feat.get("residential_units") or 0) / g * 1000.0
    feat["log_sqft_x_floors"] = float(np.log1p(g) * np.log1p(fl))
    feat["log_land_sqft"]     = float(np.log1p(lnd))
    feat["lot_coverage"]      = min(g / lnd, 10.0)
    feat["bldg_vol_proxy"]    = float(np.log1p(g * fl))
    psp = feat.get("prior_sale_price")
    feat["prior_price_psf"]   = float(psp) / g if psp else 0.0


def _lookup_nta(lat: float, lon: float, bldgclass: str) -> dict:
    """
    Resolve lat/lon → ntacode via nearest-neighbor in the training sales index,
    then map ntacode to the 4 NTA model features from meta.json encoding maps.
    Returns a dict of feature overrides to merge into predict_single kwargs.
    Falls back to global_mean_log / global median when ntacode is unknown.
    """
    if _nearby_df is None or _nearby_tree is None or _scorer is None:
        return {}

    meta      = _scorer.meta
    gml       = meta.get("global_mean_log", 13.5)
    nta_means = meta.get("nta_means", {})
    ntab_means= meta.get("nta_bldg_means", {})
    nta_stats = meta.get("nta_stats", {})

    # Nearest-neighbor lookup → ntacode
    _, idx    = _nearby_tree.query([lat, lon], k=1)
    row       = _nearby_df.row(int(idx), named=True)
    ntacode   = row.get("ntacode") or ""

    # nta_encoded
    nta_enc   = nta_means.get(ntacode, gml)

    # nta_bldg_encoded  (ntacode + "_" + first letter of bldgclass)
    bldg_pfx  = (bldgclass or "")[:1].upper()
    ntab_key  = f"{ntacode}_{bldg_pfx}"
    ntab_enc  = ntab_means.get(ntab_key, nta_enc)   # fall back to nta_enc, then gml

    # nta_sale_count + nta_median_psf
    stats      = nta_stats.get(ntacode, {})
    sale_count = float(stats.get("sale_count", 0))
    med_psf    = float(stats.get("median_psf", 0.0))

    return {
        "nta_encoded":      nta_enc,
        "nta_bldg_encoded": ntab_enc,
        "nta_sale_count":   sale_count,
        "nta_median_psf":   med_psf,
        "_resolved_nta":    ntacode,   # for logging/response only
    }


def _lookup_v11_features(ntacode: str, lat: float, lon: float,
                          zip_code: str = "") -> dict:
    """
    Resolve v11 feature values for inference:
      1. ZIP-level HPD violation severity + DOB permit intensity → from v11_zip_lookup
      2. NTA-level rodent/heat complaint density             → from v11_nta_lookup
      3. MTA station quality (CBD, route count, ADA)         → KDTree on _mta_tree

    Falls back to global medians when lookup keys are missing.
    Called after _lookup_nta() so ntacode is already resolved.
    """
    if _scorer is None:
        return {}

    meta         = _scorer.meta
    zip_lookup   = meta.get("v11_zip_lookup",  {})
    nta_lookup   = meta.get("v11_nta_lookup",  {})
    out: dict    = {}

    # ── 1. ZIP-level HPD + DOB features ──────────────────────────────
    _ZIP_COLS = ["hpd_class_b_viol_zip", "hpd_class_c_viol_zip",
                 "hpd_severity_score_zip", "dob_reno_permit_count",
                 "dob_newbld_permit_count"]
    zip_data = zip_lookup.get(zip_code, {})
    if not zip_data and zip_lookup:
        zip_data = {}
    for col in _ZIP_COLS:
        if col in zip_data:
            out[col] = float(zip_data[col])
        else:
            out[col] = _v11_zip_fallbacks.get(col, 0.0)

    # ── 2. NTA-level rodent + heat density ───────────────────────────
    _NTA_COLS = ["rat_density_nta", "heat_density_nta"]
    nta_data  = nta_lookup.get(ntacode, {})
    for col in _NTA_COLS:
        if col in nta_data:
            out[col] = float(nta_data[col])
        else:
            out[col] = _v11_nta_fallbacks.get(col, 0.0)

    # ── 3. MTA nearest-station quality ───────────────────────────────
    if _mta_tree is not None:
        try:
            _, idx = _mta_tree.query([lat, lon], k=1)
            out["nearest_station_is_cbd"]     = int(_mta_feats["is_cbd"][idx])
            out["nearest_station_route_count"] = int(_mta_feats["route_count"][idx])
            out["nearest_station_is_ada"]     = int(_mta_feats["is_ada"][idx])
        except Exception:
            out["nearest_station_is_cbd"]      = 0
            out["nearest_station_route_count"] = 1
            out["nearest_station_is_ada"]      = 0
    else:
        out["nearest_station_is_cbd"]      = 0
        out["nearest_station_route_count"] = 1
        out["nearest_station_is_ada"]      = 0

    return out


_LAG_INDEX: dict = {}


def _latest_lag_quarter(lag_map: dict, prefix: str, yrq: int) -> int:
    """Largest quarter q <= yrq with f"{prefix}_{q}" in lag_map (index built once per map)."""
    idx = _LAG_INDEX.get(id(lag_map))
    if idx is None:
        idx = {}
        for key in lag_map:
            p, q = key.rsplit("_", 1)
            idx.setdefault(p, []).append(int(q))
        idx = {p: sorted(qs) for p, qs in idx.items()}
        _LAG_INDEX[id(lag_map)] = idx
    qs = [q for q in idx.get(prefix, []) if q <= yrq]
    return qs[-1] if qs else yrq


def _lookup_v22_bt_features(ntacode: str, bldgclass: str) -> dict:
    """v22 NTA x building-type lags as train_nyc_stack.py defines them. Kept for a future retrain but
    not called at serving: the frozen v22 model scores unseen 2026 sales better with them at 0."""
    if _scorer is None:
        return {}
    import datetime as _dt
    meta = _scorer.meta
    m1, m2 = meta.get("nta_bt_lag_q_map", {}), meta.get("nta_bt_lag_q2_map", {})
    g = float(meta.get("nta_bt_lag_global_logp", 13.0))
    now = _dt.date.today()
    yrq = (now.year - 2018) * 4 + (now.month - 1) // 3
    prefix = f"{ntacode}_{(bldgclass or ' ')[0].upper()}"
    k = _latest_lag_quarter(m1, prefix, yrq)
    l1 = float(m1.get(f"{prefix}_{k}", g))
    l2 = float(m2.get(f"{prefix}_{k}", g))
    return {"nta_bt_lag1q_mean_logp": l1, "nta_bt_lag2q_mean_logp": l2, "nta_bt_logp_momentum": l1 - l2}


def _lookup_v12_features(ntacode: str) -> dict:
    """
    Resolve v12 quarterly NTA temporal features for inference.
    Uses today's year/quarter to look up Q-1 and Q-2 NTA market stats
    from the nta_lag_q_map stored in meta.json.
    """
    if _scorer is None:
        return {}
    import datetime as _dt
    meta      = _scorer.meta
    lag1_map  = meta.get("nta_lag_q_map",  {})
    lag2_map  = meta.get("nta_lag_q2_map", {})
    glb       = meta.get("nta_lag_q_globals", {})
    g_logp    = float(glb.get("mean_logp",  13.0))
    g_psf     = float(glb.get("median_psf", 500.0))
    g_cnt     = float(glb.get("count",      50.0))

    now = _dt.date.today()
    yrq = (now.year - 2018) * 4 + (now.month - 1) // 3
    # The maps end where training data ended (yrq 30 = 2025 Q3); asking for today's quarter
    # always missed and served the city-wide constant. Use the latest quarter available for this
    # NTA, with lag2 aligned to the same quarter (training semantics: Q-1 and Q-2 of one quarter).
    k = _latest_lag_quarter(lag1_map, ntacode, yrq)
    key1 = key2 = f"{ntacode}_{k}"
    r1   = lag1_map.get(key1, {})
    r2   = lag2_map.get(key2)

    lag1_logp = float(r1.get("mean_logp",  g_logp))
    lag1_psf  = float(r1.get("median_psf", g_psf))
    lag1_cnt  = float(r1.get("count",      g_cnt))
    lag2_logp = float(r2) if r2 is not None else g_logp
    momentum  = lag1_logp - lag2_logp

    return {
        "nta_lag1q_mean_logp":  lag1_logp,
        "nta_lag1q_median_psf": lag1_psf,
        "nta_lag1q_count":      lag1_cnt,
        "nta_lag2q_mean_logp":  lag2_logp,
        "nta_logp_momentum":    momentum,
    }


def _lookup_v21_bbl_feature(lat: float, lon: float, nta_median_psf: float = 0.0) -> float:
    """
    Resolve BBL → historical median $/sqft for v21 building-level price signal.
    Finds the nearest training record's BBL via KDTree, then looks up bbl_median_lookup.
    Falls back to nta_median_psf, then global bbl_hist_psf_global.
    """
    if _scorer is None:
        return 0.0
    meta       = _scorer.meta
    bbl_lookup = meta.get("bbl_median_lookup", {})
    bbl_global = float(meta.get("bbl_hist_psf_global", nta_median_psf or 0.0))
    if not bbl_lookup:
        return float(nta_median_psf) if nta_median_psf > 0 else bbl_global
    # Nearest training record → BBL
    if _nearby_df is not None and _nearby_tree is not None and "bbl" in _nearby_df.columns:
        try:
            _, idx = _nearby_tree.query([lat, lon], k=1)
            bbl_raw = _nearby_df.row(int(idx), named=True).get("bbl")
            if bbl_raw is not None:
                bbl_int = int(float(bbl_raw))
                if bbl_int in bbl_lookup:
                    return float(bbl_lookup[bbl_int])
        except Exception:
            pass
    return float(nta_median_psf) if nta_median_psf > 0 else bbl_global


def _count_comparables(lat: float, lon: float, radius_m: int = 800) -> int:
    """
    Count training-set sales within radius_m metres using the already-loaded
    cKDTree.  Returns 0 if the index is not available. Target latency < 5ms.
    """
    if _nearby_df is None or _nearby_tree is None:
        return 0
    try:
        radius_deg = radius_m / 111_000.0
        idxs = _nearby_tree.query_ball_point([lat, lon], radius_deg)
        return len(idxs)
    except Exception:
        return 0


_UNIT_CLASSES = {"D0", "D4", "C6", "C8",                                   # co-op apartments
                 "R0", "R1", "R2", "R3", "R4", "R6", "R9", "RD", "RM", "RR"}  # residential condo units


def _is_unit_class(bldgclass: str) -> bool:
    """Co-op / condo apartment classes. In the sales data these are 100% single-unit sales with no
    unit floor area: v22 learned them against the WHOLE building's area/units (D4 median 356k sqft,
    274 units). A user's own apartment size is far outside that, so the price is unreliable
    (2026 unit sales, apartment-style input: +87% median bias)."""
    c = (bldgclass or "").strip().upper()
    return c[:2] in _UNIT_CLASSES


_UNIT_COMPS: dict = {}


def _unit_comps():
    """data/processed/nyc_unit_comps.json (scripts/serving_fits/build_nyc_unit_comps.py) + KD-tree over buildings."""
    if "doc" not in _UNIT_COMPS:
        path = os.path.join(BASE, "data", "processed", "nyc_unit_comps.json")
        doc = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
        _UNIT_COMPS["doc"] = doc
        if doc:
            b = doc["buildings"]
            _UNIT_COMPS["tree"] = _cKDTree(np.array([[r[1], r[2] * 0.76] for r in b]))
            for f in ("condo", "coop"):   # recent unit sales per family (index-adjusted log price)
                pts = [r for r in doc.get("near", {}).get("sales", []) if r[2] == f]
                if pts:
                    _UNIT_COMPS[f"near_{f}"] = (_cKDTree(np.array([[r[0], r[1] * 0.76] for r in pts])),
                                                np.array([r[3] for r in pts]))
    return _UNIT_COMPS["doc"]


def _nearest_k_stable(tree, q, k: int):
    """k nearest points with a platform-independent tie-break (L-26): every point at the k-th distance is
    fetched, then ordered by (distance rounded to ~1 mm, row index). cKDTree.query alone breaks ties
    differently on arm64 and x86, which moved a co-op price 8.8% between localhost and the Space."""
    dd, _ = tree.query(q, k=k)
    dd = np.atleast_1d(dd)
    dd = dd[np.isfinite(dd)]
    if not len(dd):
        return np.array([]), np.array([], dtype=int)
    ii = np.asarray(tree.query_ball_point(q, float(dd.max()) * (1 + 1e-9) + 1e-12), dtype=int)
    d = np.sqrt(((tree.data[ii] - np.asarray(q)) ** 2).sum(axis=1))
    order = np.lexsort((ii, np.round(d, 8)))[:k]
    return d[order], ii[order]


def _nyc_unit_estimate(lat: float, lon: float, bldgclass: str, borough: int, nta: str | None, max_m: float = 35.0,
                       area_sqft: float | None = None):
    """Co-op/condo apartment price from the same building's recent unit sales (index-adjusted), shrunk
    toward the local market: log p = (n_b m_b + k m_near)/(n_b + k), m_near = median of the 10 nearest
    same-family unit sales within 1 km (fallback NTA, borough). None if no data."""
    doc = _unit_comps()
    if not doc or not _is_unit_class(bldgclass):
        return None
    fam = "condo" if (bldgclass or " ")[0].upper() == "R" else "coop"
    b = doc["buildings"]
    # nearest same-family building within max_m; ties (one building filed under two address spellings,
    # e.g. "54 STREET" / "54TH STREET") go to the record with most sales, then the lowest row (L-27):
    # cKDTree alone broke them differently on arm64 and x86
    tree = _UNIT_COMPS["tree"]
    q = np.array([lat, lon * 0.76])
    cand = [i for i in tree.query_ball_point(q, max_m / 111_000) if b[i][3] == fam]
    bld = None
    if cand:
        d = np.round(np.sqrt(((tree.data[cand] - q) ** 2).sum(axis=1)) * 111_000, 3)
        best = min(range(len(cand)), key=lambda j: (d[j], -b[cand[j]][6], cand[j]))
        bld = b[cand[best]]
    near = None
    nt = _UNIT_COMPS.get(f"near_{fam}")
    if nt is not None:
        kk, mm = doc["near"]["k"], doc["near"]["max_m"]
        dd, ii = _nearest_k_stable(nt[0], [lat, lon * 0.76], kk)
        vals = nt[1][ii[dd * 111_000 < mm]]
        if len(vals):
            near = float(np.median(vals))
    area = near
    if area is None and nta:
        area = doc["nta_fam"].get(f"{nta}|{fam}")
    if area is None:
        area = doc["borough_fam"].get(f"{borough}|{fam}")
    if area is None and bld is None:
        return None
    n, m = (bld[6], bld[7]) if bld else (0, 0.0)
    k = doc["k"]
    est = (n * m + k * area) / (n + k) if area is not None else m
    # condo: entered floor area vs the building's median unit (DOF roll), elasticity fitted out of time
    size_used = False
    cs = doc.get("condo_size") or {}
    if fam == "condo" and bld and len(bld) > 9 and bld[9] and area_sqft and area_sqft > 0 and cs.get("slope"):
        x = float(np.clip(np.log(area_sqft / bld[9]), -cs["clip"], cs["clip"]))
        est += cs["slope"] * x
        size_used = True
    if not np.isfinite(est):
        return None
    grp = "b3" if n >= 3 else ("b1" if n >= 1 else ("near" if near is not None else "area"))
    qs = doc["interval_q10_q90"]
    q = (qs.get(f"{grp}|{borough}|{fam}") or qs.get(f"{grp}|{borough}")
         or next((v for k_, v in qs.items() if k_.startswith(grp + "|") and k_.endswith(fam)), [-0.6, 0.8]))
    return {"price": int(round(float(np.exp(est)))), "low": int(round(float(np.exp(est + q[0])))),
            "high": int(round(float(np.exp(est + q[1])))), "building_sales": int(n),
            "building_address": bld[8] if bld else None, "family": fam, "evidence": grp,
            "size_used": size_used, "building_median_unit_sqft": (bld[9] if bld and len(bld) > 9 else None),
            "asof_quarter": doc["asof_quarter"], "medape_pct": doc["check"]["medape_pct"]}


# How-it-was-priced notes (building comparables): information, not a problem. The UI shows them
# neutrally and takes confidence from the calibrated range; real warnings force "low".
_NOTE_CODES = {"UNIT_COMPS_BUILDING", "UNIT_COMPS_BUILDING_SIZED"}


def _split_warnings(codes: list) -> tuple[list, list]:
    """(warnings, notes)."""
    return [c for c in codes if c not in _NOTE_CODES], [c for c in codes if c in _NOTE_CODES]


def _valuation_warnings(bldgclass: str, unit: dict | None = None) -> list:
    if unit:
        if unit.get("size_used"):
            return ["UNIT_COMPS_BUILDING_SIZED"]
        return ["UNIT_COMPS_BUILDING" if unit["building_sales"] else "UNIT_COMPS_AREA"]
    return ["APARTMENT_UNIT"] if _is_unit_class(bldgclass) else []


def _build_qc_flags(seg_medape: float, comps: int, price: float, borough: int) -> list:
    """Produce list of AVM QC flag strings for the given prediction context."""
    flags = []
    if comps < 5:                          flags.append("SPARSE_MARKET")
    if price > 3_000_000:                  flags.append("LUXURY_SEGMENT")
    if seg_medape > 30.0:                  flags.append("HIGH_UNCERTAINTY")
    if borough == 1 and price > 1_000_000: flags.append("METRO_CORE")
    return flags


def _get_shap_drivers(feat_dict: dict) -> list[FeatureDriver]:
    """Run SHAP explanation and return top 10 feature drivers."""
    row_dict  = {}
    acris_cols = set(_scorer.acris_medians.keys())

    for k in _scorer.feature_names:
        val = feat_dict.get(k, 0)
        if k in acris_cols and (val is None or (isinstance(val, float) and np.isnan(val))):
            row_dict[k] = None          # scorer will fill with training median
        elif val is None:
            row_dict[k] = None
        else:
            row_dict[k] = val

    df_row = pl.from_dicts([row_dict])

    try:
        shap_df   = _scorer.explain(df_row)
        row_vals  = {col: float(shap_df[col][0]) for col in shap_df.columns}
        top_feats = sorted(row_vals, key=lambda k: abs(row_vals[k]), reverse=True)[:10]
        drivers = []
        for fname in top_feats:
            impact  = row_vals[fname]
            raw_val = feat_dict.get(fname, 0)

            if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
                feat_val = 0.0
            else:
                try:
                    feat_val = float(raw_val)
                except (ValueError, TypeError):
                    feat_val = 0.0

            drivers.append(FeatureDriver(
                feature=fname,
                value=feat_val,
                impact=round(impact, 4),
                direction="positive" if impact > 0 else "negative",
                description=_spatial.get_feature_description(fname) if _spatial else fname,
            ))
        return drivers

    except Exception as e:
        print(f"[SHAP warning] {e}")
        import traceback
        traceback.print_exc()
        return []


# ── Routes ────────────────────────────────────────────────────────────

@app.get("/robots.txt", include_in_schema=False)
def robots_txt():
    return Response(
        content="User-agent: *\nAllow: /\nSitemap: /sitemap.xml\n",
        media_type="text/plain",
    )


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap_xml(request: Request):
    base = _public_base(request)
    urls = ["/", "/ui", "/ui/method.html", "/ui/charts.html", "/ui/batch.html", "/ui/embed.html", "/docs"]
    body = '<?xml version="1.0" encoding="UTF-8"?>\n'
    body += '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    for u in urls:
        body += f"  <url><loc>{base}{u}</loc></url>\n"
    body += "</urlset>"
    return Response(content=body, media_type="application/xml")


def _shap_in_currency(drivers: list, pred: float, total_log, scale: float = 1.0):
    """Express log-space SHAP drivers as currency amounts.

    The model predicts log1p(price), so SHAP values add up in log space:
    log1p(pred) = log1p(base) + sum(all SHAP). The base value is recovered from
    that identity and the price gap (pred - base) is shared among features in
    proportion to their SHAP value, so base + all contributions = pred exactly.
    `scale` converts a per-unit prediction (Riyadh SAR/m²) to a total.
    Returns (base_value, drivers) — drivers get a `contribution` key.
    """
    if total_log is None or not drivers or not pred or pred <= 0:
        return None, drivers
    base = float(np.expm1(np.log1p(pred) - total_log))
    per_log = (pred - base) / total_log if abs(total_log) > 1e-9 else pred
    for d in drivers:
        d["contribution"] = round(per_log * float(d["impact"]) * scale)
    return round(base * scale), drivers


@app.get("/", tags=["Info"], include_in_schema=False)
def root():
    landing_path = os.path.join(_FRONTEND_DIR, "landing.html")
    if os.path.exists(landing_path):
        return FileResponse(landing_path, media_type="text/html")
    return RedirectResponse(url="/docs")


@app.get("/ui", tags=["Info"], include_in_schema=False)
def app_ui():
    """Serve the map application UI."""
    index_path = os.path.join(_FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, media_type="text/html")
    return RedirectResponse(url="/docs")


@app.get("/api", tags=["Info"])
def api_info(request: Request):
    """API info and available endpoints."""
    base = _public_base(request)
    return {
        "name":        "THAMAN Property Valuation API",
        "version":     "2.2.0",
        "description": "AI-powered property valuation for NYC and Riyadh",
        "model":       "XGBoost + LightGBM + CatBoost Stack v22 (134 features, spatial CV validated)",
        "performance": {
            "R2_holdout":   0.6495,
            "MedAPE_pct":   20.32,
            "MAE_usd":      1065028,
            "base_xgb_r2":  0.6409,
            "base_lgb_r2":  0.6386,
        },
        "endpoints": {
            "GET  /api":           "API info (this response)",
            "GET  /health":        "Health check",
            "GET  /bldgclasses":   "List valid NYC building class codes",
            "POST /predict":       "NYC price estimate (USD)",
            "POST /predict/riyadh":"Riyadh price estimate (SAR/m²)",
            "POST /batch":         "NYC batch predictions (up to 50)",
            "POST /batch/riyadh":  "Riyadh batch predictions (up to 50)",
            "GET  /ui":            "Interactive map (browser)",
            "GET  /riyadh/stats":  "Riyadh market analytics",
        },
        "docs": f"{base}/docs",
        "ui":   f"{base}/ui",
    }


@app.get("/health", tags=["Info"])
def health():
    """Health check — confirms model and spatial data are loaded."""
    last_trained = None
    model_version = None
    if _scorer and _scorer.meta:
        last_trained  = _scorer.meta.get("trained_at") or _scorer.meta.get("timestamp")
        model_version = _scorer.meta.get("stack", {}).get("version")
    if not (_scorer and _spatial):
        status = "loading"
    elif _integrity["checked"] and not _integrity["ok"]:
        status = "degraded"
    else:
        status = "ok"
    return {
        "status":            status,
        "model_loaded":      _scorer  is not None,
        "spatial_loaded":    _spatial is not None,
        "model_version":     model_version,
        "last_trained_date": last_trained,
        "integrity":         _integrity,
        "jeddah_loaded":     _jeddah is not None,
        "data_freshness":    _data_freshness(),
        "libs":              _LIBS,
        "timestamp":         datetime.datetime.now().isoformat(),
    }


def _lib_versions() -> dict:
    """Installed versions of the libraries the models were pickled with (must match requirements.in)."""
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version()}
    for p in ("xgboost", "lightgbm", "catboost", "scikit-learn", "numpy", "pandas", "shap"):
        out[p] = None
        for dist in (p, f"{p}-cpu"):          # the Space installs xgboost-cpu (same code, no GPU library)
            try:
                out[p] = md.version(dist)
                break
            except md.PackageNotFoundError:
                continue
    return out


_LIBS = _lib_versions()


def _data_freshness() -> dict:
    """How old the price lookups behind the top features are (stale lookups silently bias prices:
    both cities shipped v12-era / 2025-Q3 lags until 2026-12-09). quarters_stale = today − latest."""
    now = datetime.date.today()
    cur = now.year * 4 + (now.month - 1) // 3
    out = {}
    if _scorer is not None:
        keys = _scorer.meta.get("nta_lag_q_map", {})
        if keys:
            q = max(int(k.rsplit("_", 1)[1]) for k in keys) - 1          # key quarter q holds Q-1 data
            y, qq = 2018 + q // 4, q % 4 + 1
            # informational: the frozen v22 model barely uses these (ablation 2026-12-09) and the
            # trainer's row population can't be rebuilt from the sales file, so no refresh/alert
            out["nyc_nta_lags"] = {"latest": f"{y} Q{qq}", "quarters_stale": cur - (y * 4 + qq - 1),
                                   "alert_if_stale": False}
        rq = (_scorer._riyadh_meta or {}).get("serving_lags_asof_quarter") if hasattr(_scorer, "_riyadh_meta") else None
        if rq:
            y, qq = int(rq) // 10, int(rq) % 10
            out["riyadh_district_type_lags"] = {"latest": f"{y} Q{qq}", "quarters_stale": cur - (y * 4 + qq - 1),
                                                "alert_if_stale": True}
    if _jeddah is not None:   # Jeddah Stack v1: district x type lags end at the last MOJ quarter in training
        jq = int(_jeddah.tables["data_quarter"])
        y, qq = jq // 10, jq % 10
        out["jeddah_district_type_lags"] = {"latest": f"{y} Q{qq}", "quarters_stale": cur - (y * 4 + qq - 1),
                                            "alert_if_stale": True}
    # NYC market layer (apartment comparables, calibration): latest sale it was fitted on.
    # NYC is fully frozen since 2026-12-16 (project focus is Saudi cities; NYC training data archived
    # to the private backup), so this is informational only and never alerts.
    try:
        cal = json.load(open(os.path.join(BASE, "data", "processed", "nyc_market_calibration.json"), encoding="utf-8"))
        d = datetime.date.fromisoformat(cal["period"][1])
        out["nyc_sales"] = {"latest": f"{d.year} Q{(d.month - 1) // 3 + 1}", "latest_sale": d.isoformat(),
                            "quarters_stale": cur - (d.year * 4 + (d.month - 1) // 3), "alert_if_stale": False}
    except Exception:
        pass
    return out


@app.get("/metrics", tags=["Info"])
def model_metrics():
    """Live model performance metrics for both cities — fed into analytics dashboard."""
    nyc, riy = {}, {}

    if _scorer and _scorer.meta:
        m   = _scorer.meta
        stk = m.get("stack", {})
        bor = m.get("segment_by_borough", {})
        nyc = {
            "version":      stk.get("version", "v19"),
            "n_features":   int(m.get("n_features", len(m.get("feature_names", [])))),
            "hold_r2":      round(float(stk.get("r2_holdout",     0.6514)), 4),
            "hold_medape":  round(float(stk.get("medape_holdout", 20.33)),  2),
            "hold_mae_usd": int(stk.get("mae_holdout", 1_058_335)),
            "oof_r2":       round(float(m.get("oof_r2",    0.6473)), 4),
            "oof_medape":   round(float(m.get("oof_medape", 22.25)), 2),
            "n_train":      int(m.get("n_train",   157_329)),
            "n_hold":       int(m.get("n_holdout",  27_763)),
            "trained_at":   m.get("trained_at", ""),
            "by_borough":   {k: round(float(v.get("medape", 0)), 2) for k, v in bor.items()},
            "base_models": {
                "XGB-A": round(float(stk.get("xgb_a",  {}).get("r2_holdout",  0.6459)), 4),
                "XGB-B": round(float(stk.get("xgb_b",  {}).get("r2_holdout",  0.6437)), 4),
                "LGB":   round(float(stk.get("lightgbm",{}).get("r2_holdout", 0.6464)), 4),
                "CAT":   round(float(stk.get("catboost",{}).get("r2_holdout", 0.6495)), 4),
                "Stack": round(float(stk.get("r2_holdout", 0.6514)), 4),
            },
            "base_medape": {
                "XGB-A": round(float(stk.get("xgb_a",  {}).get("medape_holdout", 20.45)), 2),
                "XGB-B": round(float(stk.get("xgb_b",  {}).get("medape_holdout", 20.22)), 2),
                "LGB":   round(float(stk.get("lightgbm",{}).get("medape_holdout", 20.81)), 2),
                "CAT":   round(float(stk.get("catboost",{}).get("medape_holdout", 20.60)), 2),
                "Stack": round(float(stk.get("medape_holdout", 20.33)), 2),
            },
        }

    if _scorer and hasattr(_scorer, "_riyadh_meta"):
        rm  = _scorer._riyadh_meta
        _racc = _riyadh_accuracy()
        _racc_cv, _racc_deeds = _racc.get("cv_unseen_district") or {}, _racc.get("deeds") or {}
        riy = {
            "version":     rm.get("model_version", "riyadh_v11"),
            "n_features":  int(rm.get("n_features", 140)),
            # hybrid: residential plots are priced by the plots stack (v18 + 7 time-adjusted columns)
            "plots_n_features": len((rm.get("plots_model") or {}).get("feature_names") or []) or None,
            "hold_r2":     round(float(rm.get("holdout_r2",       0.8003)), 4),
            "hold_medape": round(float(rm.get("holdout_medape_pct", 15.56)), 2),
            "hold_mae":    round(float(rm.get("holdout_mae_sar_sqm",   980)), 1),
            # CV with in-fold district stats (L-43; the district's earlier prices stay); the meta's OOF is leaky
            "oof_r2":      _racc_cv.get("r2"),
            "oof_medape":  _racc_cv.get("medape_pct"),
            "oof_method":  "district with known price history, in-fold district stats (L-43)",
            "cv_no_history_r2":     (_racc.get("cv_no_history") or {}).get("r2"),
            "cv_no_history_medape": (_racc.get("cv_no_history") or {}).get("medape_pct"),
            "hold_unit":   "district × type × quarter cells (median of >= 3 deeds)",
            "deed_medape": _racc_deeds.get("medape_pct"),
            "deed_n":      _racc_deeds.get("n"),
            "deed_period": _racc_deeds.get("period"),
            "deed_by_type": _racc_deeds.get("by_type"),   # single deeds per type (How we price page)
            "n_train":     int(rm.get("train_rows",   7258)),
            "n_hold":      int(rm.get("holdout_rows", 1727)),
            "trained_at":  rm.get("trained_at", ""),
            "by_type":     rm.get("segment_by_type", {
                "apartment":        15.65,
                "villa":            13.37,
                "residential_plot": 24.67,
                "building":         23.35,
            }),
        }

    jed = {}
    if _jeddah is not None:   # Jeddah Stack v1: single MOJ deeds, served style, every deed, mean of 6 seeds
        jm = _jeddah.meta
        jed = {
            "version":        jm.get("model_version"),
            "n_features":     len(jm.get("feature_names") or []),
            "n_train":        jm.get("train_rows"),
            "trained_through": jm.get("trained_through_quarter"),
            "deed_medape":    jm.get("holdout_medape_pct"),
            "deed_n":         jm.get("holdout_n"),
            "deed_period":    jm.get("holdout"),
            "baseline_medape": jm.get("holdout_baseline_medape_pct"),
            "clean_deeds_medape": jm.get("holdout_medape_clean_deeds_pct"),
            "cv_medape":      jm.get("oof_medape_pct"),
            "by_type":        {t: {"medape": v.get("medape_served"), "baseline": v.get("baseline_served")}
                               for t, v in (jm.get("segment_by_type") or {}).items()},
        }

    return {"nyc": nyc, "riyadh": riy, "jeddah": jed, "live_accuracy": _live_accuracy()}


def _live_accuracy() -> dict:
    """Accuracy on sales the models never saw (out of time), from the fitted serving files. Each row:
    what, MedAPE before -> after the serving step, test size, period. Missing files are skipped."""
    def load(name):
        p = os.path.join(BASE, "data", "processed", name)
        try:
            return json.load(open(p, encoding="utf-8"))
        except Exception:
            return None
    rows = []
    cal = load("nyc_market_calibration.json")
    if cal:
        t = cal["temporal_check"]
        rows.append({"id": "nyc_buildings", "city": "nyc", "before": t["medape_before"], "after": t["medape_after"],
                     "n": t["test_rows"], "since": t["fit_before"]})
    uc = load("nyc_unit_comps.json")
    if uc:
        c = uc["check"]
        rows.append({"id": "nyc_apartments", "city": "nyc", "before": None, "after": c["medape_pct"], "n": c["n"],
                     "since": "2026-01-01", "range_coverage": c.get("range_coverage_h2_pct"),
                     "by_family": c.get("medape_by_family")})
    sz = load("riyadh_size_adjustment.json")
    if sz:
        c = sz["check"]
        rows.append({"id": "riyadh_deals", "city": "riyadh", "before": c["medape_before"], "after": c["medape_after"],
                     "n": c["test_deals"], "since": c["fit_before"], "by_type": c.get("by_type")})
    if _jeddah is not None:
        jm = _jeddah.meta
        rows.append({"id": "jeddah_deeds", "city": "jeddah", "before": jm.get("holdout_baseline_medape_pct"),
                     "after": jm.get("holdout_medape_pct"), "n": jm.get("holdout_n"), "since": "2026-04-01",
                     "by_type": {("residential_plot" if t == "plot" else t): [v.get("baseline_served"), v.get("medape_served")]
                                 for t, v in (jm.get("segment_by_type") or {}).items()}})
    ranges = {}
    for city in ("nyc", "riyadh"):
        cf = load(f"conformal_{city}.json")
        if cf:
            t = cf["temporal_check"]
            # the groups serving uses: NYC borough x tier x recency; Riyadh type x district dispersion (L-46)
            best = (t.get("mondrian_borough_tier_recency") or t.get("mondrian_type_dispersion_recency")
                    or t.get("mondrian_type_tier_recency") or {})
            ranges[city] = {"coverage_pct": round(best.get("coverage", 0) * 100, 1),
                            "median_half_width_pct": best.get("median_half_width_pct"), "level_pct": round(cf["level"] * 100)}
    if _jeddah is not None:
        rc = _jeddah.meta.get("range_coverage_Q3_fit_on_Q2") or {}
        if rc.get("all"):
            ranges["jeddah"] = {"coverage_pct": rc["all"]["coverage"], "median_half_width_pct": rc.get("median_half_width_pct"),
                                "level_pct": round(_jeddah.meta.get("interval_level", 0.8) * 100)}
    mon = load("monitor_benchmark.json")
    return {"rows": rows, "ranges": ranges,
            "monitor_baseline": (mon or {}).get("baseline", {}), "monitor_built": (mon or {}).get("built")}


# Feature category mapping for UI grouping
_FEAT_CATEGORY = {
    # Structural
    "gross_sqft": "Structural", "lot_area_sqft": "Structural", "numfloors": "Structural",
    "building_age": "Structural", "builtfar": "Structural", "log_land_sqft": "Structural",
    "lot_coverage": "Structural", "bldg_vol_proxy": "Structural", "far_utilization": "Structural",
    "units_res": "Structural", "units_total": "Structural",
    # Price / Assessment
    "prior_sale_price": "Valuation", "assessland": "Valuation", "assesstot": "Valuation",
    "prior_price_psf": "Valuation", "log_exempt_amount": "Valuation",
    # Location encoding
    "borough": "Location", "latitude": "Location", "longitude": "Location",
    "bldgclass_encoded": "Location", "borough_bldg_encoded": "Location",
    "nta_encoded": "Location", "nta_bldg_encoded": "Location",
    "dist_midtown_m": "Location", "dist_downtown_m": "Location",
    # Transit
    "dist_subway_m": "Transit", "nearest_station_is_express": "Transit",
    "nearest_station_route_count": "Transit", "nearest_station_is_ada": "Transit",
    "nearest_station_is_cbd": "Transit", "dist_bus_m": "Transit",
    "dist_commuter_rail_m": "Transit", "commuter_rail_1km": "Transit",
    "log_dist_citibike_m": "Transit", "citibike_500m": "Transit",
    # Parks / Nature
    "dist_park_m": "Parks/Nature", "tree_count_200m": "Parks/Nature",
    "log_dist_large_park_m": "Parks/Nature", "log_dist_flagship_park_m": "Parks/Nature",
    "log_dist_waterfront_m": "Parks/Nature", "waterfront_200m": "Parks/Nature",
    "dist_bike_lane_m": "Parks/Nature",
    # Safety / QoL complaints
    "crime_rate_nta": "Safety/QoL", "noise_density_nta": "Safety/QoL",
    "rat_density_nta": "Safety/QoL", "heat_density_nta": "Safety/QoL",
    "hpd_class_b_viol_zip": "Safety/QoL", "hpd_class_c_viol_zip": "Safety/QoL",
    "hpd_severity_score_zip": "Safety/QoL",
    # POI / Amenities
    "dist_hospital_m": "Amenities", "dist_school_m": "Amenities",
    "dist_waterfront_m": "Amenities",
    "dob_reno_permit_count": "Amenities", "dob_newbld_permit_count": "Amenities",
    # Socioeconomic
    "log_tract_median_income": "Socioeconomic", "median_income_nta": "Socioeconomic",
    "is_historic_dist": "Socioeconomic", "in_flood_zone": "Socioeconomic",
    "is_landmark": "Socioeconomic",
    # Temporal / Market
    "mortgage_rate_30yr": "Market", "sale_year": "Market",
    "nta_logp_momentum": "Market", "nta_lag1q_mean_logp": "Market",
    "nta_lag1q_median_psf": "Market", "nta_lag1q_count": "Market",
    "nta_lag2q_mean_logp": "Market", "nta_price_trend_slope": "Market",
    "nta_sale_count": "Market", "nta_median_psf": "Market",
    "bbl_hist_psf": "Valuation",   # v21: building-level historical price signal
}

_feat_importance_cache: dict | None = None

@app.get("/feature-importance", tags=["Info"])
def feature_importance(city: str = "nyc", top_n: int = 25):
    """Feature importance (LGB gain-based) with category grouping for charts dashboard."""
    global _feat_importance_cache
    if _feat_importance_cache and city in _feat_importance_cache:
        return _feat_importance_cache[city]

    if not _scorer:
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = {}

    if city == "nyc":
        stk       = joblib.load(os.path.join(BASE, "models", "thaman_stack.pkl"))
        feat_names = _scorer.meta.get("feature_names", [])
        lgb_model  = stk.get("lgb")
        if lgb_model is None:
            raise HTTPException(status_code=404, detail="LGB model not found in pkl")
        fi   = lgb_model.feature_importances_
        fn   = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in range(len(fi))]
        # Normalize 0-100
        fi_norm = fi / fi.max() * 100 if fi.max() > 0 else fi
        pairs = sorted(zip(fn, fi_norm.tolist()), key=lambda x: -x[1])[:top_n]
        result = [
            {
                "feature":  name,
                "importance": round(score, 2),
                "category": _FEAT_CATEGORY.get(name, "Other"),
            }
            for name, score in pairs
        ]

    elif city == "riyadh":
        import pickle as _pkl
        with open(os.path.join(BASE, "models", "riyadh_stack.pkl"), "rb") as _f:
            rstk = _pkl.load(_f)
        feat_names = _scorer._riyadh_meta.get("feature_names", [])
        lgb_model  = rstk.get("lgb")
        if lgb_model is None:
            raise HTTPException(status_code=404, detail="Riyadh LGB not found")
        fi   = lgb_model.feature_importances_
        fn   = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in range(len(fi))]
        fi_norm = fi / fi.max() * 100 if fi.max() > 0 else fi
        pairs = sorted(zip(fn, fi_norm.tolist()), key=lambda x: -x[1])[:top_n]
        result = [
            {"feature": name, "importance": round(score, 2), "category": "Other"}
            for name, score in pairs
        ]

    if not _feat_importance_cache:
        _feat_importance_cache = {}
    _feat_importance_cache[city] = result
    return result


@app.get("/scatter", tags=["Info"])
def scatter_data(city: str = "nyc"):
    """Return predicted-vs-actual scatter plot data for thesis charts.
    Generated by scripts/figures/generate_scatter.py; cached as JSON files in data/processed/.
    """
    fname = "scatter_nyc.json" if city == "nyc" else "scatter_riyadh.json"
    path  = os.path.join(BASE, "data", "processed", fname)
    if not os.path.exists(path):
        raise HTTPException(status_code=404,
            detail=f"Scatter data for '{city}' not yet generated. "
                   f"Run: python scripts/figures/generate_scatter.py")
    with open(path) as f:
        return json.load(f)


@app.get("/bldgclasses", tags=["Reference"])
def get_bldgclasses():
    """Return all valid NYC building class codes that the model recognises."""
    if not _scorer:
        raise HTTPException(status_code=503, detail="Model not loaded")
    known_classes = sorted(_scorer.bldgclass_means.keys())
    return {
        "total":       len(known_classes),
        "bldgclasses": known_classes,
        "common_examples": BLDGCLASS_DESCRIPTIONS,
        "note": (
            "Pass bldgclass to /predict. "
            "Unknown classes fall back to global mean. "
            "Note: D-class codes (D1–D4) represent entire elevator BUILDINGS, "
            "not individual units. For unit-level condos use R1."
        ),
    }


def _nyc_feature_dict(req: PredictRequest, spatial_feats: dict) -> tuple[dict, str]:
    """NYC model inputs of one request (shared by /predict and /batch): feature row, NTA lookup, v11 (HPD/DOB by
    ZIP, rat/heat by NTA, MTA), v12 NTA temporal look-back, v21 BBL history. Returns (features, resolved NTA)."""
    feat_dict = _build_feature_row(req, spatial_feats)
    nta_override = _lookup_nta(req.latitude, req.longitude, req.bldgclass)
    resolved_nta = nta_override.pop("_resolved_nta", "")
    feat_dict.update(nta_override)   # overrides defaults (global_mean_log) with real NTA values
    zip_str = ""
    if _nearby_df is not None and _nearby_tree is not None and "zip_code" in _nearby_df.columns:
        try:
            _, nidx = _nearby_tree.query([req.latitude, req.longitude], k=1)
            zip_raw = _nearby_df.row(int(nidx), named=True).get("zip_code")
            zip_str = str(int(zip_raw)).zfill(5) if zip_raw else ""
        except Exception:
            pass
    feat_dict.update(_lookup_v11_features(resolved_nta, req.latitude, req.longitude, zip_str))
    feat_dict.update(_lookup_v12_features(resolved_nta))
    # v22 NTA x building-type lags are NOT served (left 0): filling them with the stored lag values
    # made unseen-2026 MedAPE worse (22.7% -> 24.7%, more negative bias); the deployed model behaves as
    # if trained without them. See _lookup_v22_bt_features / 2026-12-09 ablation.
    nta_psf = float(feat_dict.get("nta_median_psf", 0.0) or 0.0)
    feat_dict["bbl_hist_psf"] = _lookup_v21_bbl_feature(req.latitude, req.longitude, nta_psf)
    return feat_dict, resolved_nta


@app.post("/predict", response_model=None, tags=["Prediction"])
def predict(req: PredictRequest, explain: bool = True):
    """
    Predict the market value of a NYC property.

    **Required fields**: latitude, longitude, gross_square_feet,
    building_age, bldgclass, borough, numfloors, residential_units.

    All spatial features (subway distance, crime rate, school district, etc.)
    are automatically computed from the lat/lng coordinates.

    Returns the predicted price with a calibrated 80% range (split conformal, borough x price tier; or the
    building-comparables range for co-op/condo units) and top SHAP drivers.
    """
    if not _scorer or not _spatial:
        raise HTTPException(status_code=503, detail="Model not loaded. Please wait for startup.")

    # 1. Auto-compute spatial features from lat/lng
    try:
        spatial_feats = _spatial.lookup(req.latitude, req.longitude)
    except Exception as e:
        _log.exception("NYC spatial lookup failed")
        raise HTTPException(status_code=500, detail="Spatial lookup failed.") from e

    # 2. Feature row + NTA / v11 / v12 / v21 lookups (shared with /batch)
    feat_dict, _resolved_nta = _nyc_feature_dict(req, spatial_feats)

    # 3. Run prediction
    try:
        _nyc_derived_features(feat_dict)   # after NTA overrides (income/crime may change)
        result = _scorer.predict_single(_explain="full" if explain else "later", **feat_dict)
        _nyc_calibrate(result, req.borough, req.bldgclass)
    except Exception as e:
        _log.exception("NYC prediction failed")
        raise HTTPException(status_code=500, detail="Model prediction failed.") from e

    # 3b. AVM QC: comparable count (hit rate) + quality flags
    comp_count  = _count_comparables(req.latitude, req.longitude)
    seg_medape  = result.get("segment_medape_pct", result["medape_test_pct"])
    qc_flags    = _build_qc_flags(seg_medape, comp_count,
                                   result["predicted_price"], req.borough)
    _unit       = _nyc_unit_estimate(req.latitude, req.longitude, req.bldgclass, req.borough, _resolved_nta or None,
                                     area_sqft=req.gross_square_feet)
    _warnings   = _valuation_warnings(req.bldgclass, _unit)
    qc_flags   += _warnings
    avm_qc_dict = {
        "confidence_score":    result.get("confidence_score", 0),
        "confidence_grade":    result.get("confidence_grade", "D"),
        "segment_medape_pct":  seg_medape,
        "comparables_found":   comp_count,
        "comparables_radius_m": 800,
        "sparse_market":       comp_count < 5,
        "qc_flags":            qc_flags,
    }

    # 4. SHAP explanations — prefer scorer's CatBoost SHAP (top_drivers), fall back to XGB explain()
    scorer_drivers = [dict(d) for d in result.get("top_drivers", [])]
    _shap_base, scorer_drivers = _shap_in_currency(
        scorer_drivers, float(result["predicted_price"]), result.get("shap_total_log"))
    if scorer_drivers:
        drivers = [
            FeatureDriver(
                feature=d["feature"],
                value=d["value"],
                impact=d["impact"],
                direction=d["direction"],
                description=d["description"],
            )
            for d in scorer_drivers
        ]
    elif explain:
        drivers = _get_shap_drivers(feat_dict)
    else:
        drivers = []   # price-first request: the client asks again with explain=true (cache hit)

    # 5. Build response
    bc_desc = BLDGCLASS_DESCRIPTIONS.get(
        req.bldgclass.upper().strip(),
        f"Building class {req.bldgclass.upper()}"
    )

    def _safe_int(v, default=0):
        try:
            return int(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else default
        except (ValueError, TypeError):
            return default

    def _safe_round(v, n=0, default=0.0):
        try:
            return round(float(v), n) if v is not None and not (isinstance(v, float) and np.isnan(v)) else default
        except (ValueError, TypeError):
            return default

    # v16 NTA lookup (pre-compute before dict construction)
    _v16_lu  = _scorer.meta.get("v16_nta_lookup", {}).get(_resolved_nta, {})
    _v16_gh  = _scorer.meta.get("v16_global_hist_rate",  0.0838)
    _v16_gf  = _scorer.meta.get("v16_global_flood_rate", 0.0834)
    # v17 NTA lookup (tax exemption)
    _v17_ex  = _scorer.meta.get("v17_nta_log_exempt", {}).get(_resolved_nta,
               _scorer.meta.get("v17_global_log_exempt", 0.0))
    # v18 NTA lookup (census tract median household income)
    _v18_inc = _scorer.meta.get("v18_nta_log_income", {}).get(_resolved_nta,
               _scorer.meta.get("v18_global_log_income", 10.8))

    # Spatial summary (human-readable subset)
    spatial_summary = {
        "dist_subway_m":              _safe_round(spatial_feats.get("dist_subway_m")),
        "dist_bus_m":                 _safe_round(spatial_feats.get("dist_bus_m")),
        "dist_park_m":                _safe_round(spatial_feats.get("dist_park_m")),
        "dist_school_m":              _safe_round(spatial_feats.get("dist_school_m")),
        "dist_hospital_m":            _safe_round(spatial_feats.get("dist_hospital_m")),
        "nearest_station_is_express": _safe_int(spatial_feats.get("nearest_station_is_express")),
        "airbnb_count_500m":          _safe_int(spatial_feats.get("airbnb_count_500m")),
        "poi_count_500m":             _safe_round(spatial_feats.get("poi_count_500m")),
        "crime_rate_nta":             _safe_round(spatial_feats.get("crime_rate_nta"), 1),
        "noise_density_nta":          _safe_round(spatial_feats.get("noise_density_nta"), 1),
        "median_income_nta":          _safe_round(spatial_feats.get("median_income_nta")),
        "school_district":            _safe_int(spatial_feats.get("school_district")),
        "district_avg_score":         _safe_round(spatial_feats.get("district_avg_score"), 1),
        "mortgage_rate_30yr":         spatial_feats.get("mortgage_rate_30yr", 0.0),
        # New Overture QoL POI counts (v13)
        "poi_gym_500m":               _safe_int(spatial_feats.get("poi_gym_500m")),
        "poi_cafe_500m":              _safe_int(spatial_feats.get("poi_cafe_500m")),
        "poi_pharmacy_500m":          _safe_int(spatial_feats.get("poi_pharmacy_500m")),
        "poi_grocery_500m":           _safe_int(spatial_feats.get("poi_grocery_500m")),
        "poi_atm_500m":               _safe_int(spatial_feats.get("poi_atm_500m")),
        "poi_urgent_care_500m":       _safe_int(spatial_feats.get("poi_urgent_care_500m")),
        "poi_library_500m":           _safe_int(spatial_feats.get("poi_library_500m")),
        "poi_cinema_500m":            _safe_int(spatial_feats.get("poi_cinema_500m")),
        "poi_childcare_500m":         _safe_int(spatial_feats.get("poi_childcare_500m")),
        "poi_beauty_500m":            _safe_int(spatial_feats.get("poi_beauty_500m")),
        "poi_hotel_500m":             _safe_int(spatial_feats.get("poi_hotel_500m")),
        "poi_restaurant_500m":        _safe_int(spatial_feats.get("poi_restaurant_500m")),
        "poi_bar_500m":               _safe_int(spatial_feats.get("poi_bar_500m")),
        "citibike_500m":              _safe_int(spatial_feats.get("citibike_500m")),
        "dist_citibike_m":            _safe_round(spatial_feats.get("dist_citibike_m")),
        "dist_commuter_rail_m":       _safe_round(spatial_feats.get("dist_commuter_rail_m")),
        "commuter_rail_1km":          _safe_int(spatial_feats.get("commuter_rail_1km")),
        # v16: LPC historic district + FEMA flood zone (NTA-level rates via _resolved_nta)
        "is_historic_dist": round(float(_v16_lu.get("is_historic_dist", _v16_gh)), 2),
        "in_flood_zone":    round(float(_v16_lu.get("in_flood_zone",    _v16_gf)), 2),
        "is_landmark":      round(float(_v16_lu.get("is_landmark",       0.0)),    3),
        # v17: tax exemption NTA-level average
        "log_exempt_amount": round(float(_v17_ex), 3),
        # v18: census tract median household income (NTA-level average)
        "log_tract_median_income": round(float(_v18_inc), 3),
        # v19: park size-stratified distances
        "dist_large_park_m":    _safe_round(spatial_feats.get("dist_large_park_m")),
        "dist_flagship_park_m": _safe_round(spatial_feats.get("dist_flagship_park_m")),
        # v20: waterfront proximity
        "dist_waterfront_m":    _safe_round(spatial_feats.get("dist_waterfront_m")),
        "waterfront_200m":      _safe_int(spatial_feats.get("waterfront_200m")),
    }

    # Per-unit rates (sqft = input; sqm via conversion 1 sqft = 0.0929 m²)
    _sqft = req.gross_square_feet or 0
    _sqm  = _sqft * 0.0929
    _pred = _unit["price"] if _unit else result["predicted_price"]
    _per_area = not _unit or bool(_unit.get("size_used"))      # unit comps use the area only for sized condos
    price_per_sqft = round(_pred / _sqft) if _sqft > 0 and _per_area else None
    price_per_sqm  = round(_pred / _sqm)  if _sqm  > 0 and _per_area else None

    # Asking-price overlay: Redfin borough spread
    _borough_name = BOROUGH_NAMES.get(req.borough, str(req.borough))
    _nyc_row      = _nyc_spreads.get(_borough_name, {})
    _nyc_asking_psqm = _nyc_row.get("redfin_median_psqm") if _nyc_row else None
    _nyc_spread_pct  = _nyc_row.get("spread_pct") if _nyc_row else None
    if _nyc_asking_psqm is None:
        _nyc_spread_pct  = _nyc_spread_global
        _nyc_asking_psqm = (price_per_sqm or 0) * (1 + _nyc_spread_global / 100.0)
    _nyc_asking_total = int(round(_nyc_asking_psqm * (_sqm or 1))) if _nyc_asking_psqm else None

    # Calibrated range (conformal, 80% coverage on unseen 2026 sales) replaces the ±segment-MedAPE band,
    # which covered only 42% of those sales.
    _ci = _nyc_interval(float(_pred), int(req.borough))
    _lo, _hi = (round(_ci[0]), round(_ci[1])) if _ci else (result["confidence_low"], result["confidence_high"])
    if _unit:   # apartment: same-building comparables, not the building-level model (no SHAP for this price)
        _ci = (_unit["low"], _unit["high"], 0.8, "building_comparables")
        _lo, _hi = _unit["low"], _unit["high"]
        drivers, _shap_base = [], None

    return {
        "predicted_price":    _pred,
        "price_per_sqft":     price_per_sqft,
        "price_per_sqm":      price_per_sqm,
        "confidence_low":     _lo,
        "confidence_high":    _hi,
        "confidence_note":    (f"{round(_ci[2] * 100)}% calibrated range ({_ci[3]})" if _ci
                               else f"±{round(seg_medape, 1)}% segment MedAPE confidence interval"),
        "interval_level":     _ci[2] if _ci else None,
        "interval_method":    _ci[3] if _ci else None,
        "model":              "nyc_unit_comps_v1" if _unit else result["model"],
        "r2_test":            result["r2_test"],
        "medape_pct":         _unit["medape_pct"] if _unit else result["medape_test_pct"],
        "valuation_method":   "building_comparables" if _unit else "model",
        "unit_comparables":   _unit,
        "borough_name":       _borough_name,
        "bldgclass_description": bc_desc,
        "spatial_features":   spatial_summary,
        "top_drivers":        [d.model_dump() for d in drivers],
        "shap_base_value":    _shap_base,
        "explained":          bool(explain or _unit),
        "avm_qc":             avm_qc_dict,
        "valuation_warnings": _split_warnings(_warnings)[0],
        "valuation_notes":    _split_warnings(_warnings)[1],
        "market_calibration": result.get("market_calibration"),
        "nta_code":           _resolved_nta or None,
        "asking_price_psqm":  int(round(_nyc_asking_psqm)) if _nyc_asking_psqm else None,
        "asking_price_total": _nyc_asking_total,
        "asking_spread_pct":  round(float(_nyc_spread_pct), 1) if _nyc_spread_pct is not None else None,
        "asking_price_source": "Redfin",
    }


@app.post("/batch", tags=["Prediction"])
def predict_batch(requests: list[PredictRequest]):
    """
    Predict prices for multiple properties at once (max 50).
    Returns a list of prediction results in the same order as input.
    """
    if not _scorer or not _spatial:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Batch size limit is 50 properties.")

    results = []
    for i, req in enumerate(requests):
        try:
            spatial_feats = _spatial.lookup(req.latitude, req.longitude)
            feat_dict, _b_nta = _nyc_feature_dict(req, spatial_feats)   # same pipeline as /predict
            _nyc_derived_features(feat_dict)
            result        = _scorer.predict_single(_explain="none", **feat_dict)
            _nyc_calibrate(result, req.borough, req.bldgclass)
            _u = _nyc_unit_estimate(req.latitude, req.longitude, req.bldgclass, req.borough, _b_nta or None,
                                    area_sqft=req.gross_square_feet)
            results.append({
                "index":           i,
                "predicted_price": _u["price"] if _u else result["predicted_price"],
                "confidence_low":  _u["low"] if _u else result["confidence_low"],
                "confidence_high": _u["high"] if _u else result["confidence_high"],
                "borough_name":    BOROUGH_NAMES.get(req.borough, str(req.borough)),
                "bldgclass":       req.bldgclass,
                "valuation_method": "building_comparables" if _u else "model",
                "valuation_warnings": _split_warnings(_valuation_warnings(req.bldgclass, _u))[0],
                "valuation_notes":    _split_warnings(_valuation_warnings(req.bldgclass, _u))[1],
            })
        except Exception as e:
            results.append({"index": i, "error": _public_error(e)})

    return {"count": len(results), "results": results}


@app.post("/batch/riyadh", tags=["Prediction"])
def predict_batch_riyadh(requests: list[RiyadhPredictRequest]):
    """
    Predict prices for multiple Riyadh properties at once (max 50).
    Calls predict_riyadh() internally — same feature pipeline, no duplication.
    """
    if not _riyadh_spatial or not _scorer or not hasattr(_scorer, "predict_riyadh"):
        raise HTTPException(status_code=503, detail="Riyadh model not loaded.")
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Batch size limit is 50 properties.")

    results = []
    for i, req in enumerate(requests):
        try:
            resp = predict_riyadh(req)
            results.append({
                "index":               i,
                "predicted_price_sqm": resp.predicted_price_sqm,
                "predicted_total_sar": resp.predicted_total_sar,
                "confidence_low_sqm":  resp.confidence_low_sqm,
                "confidence_high_sqm": resp.confidence_high_sqm,
                "confidence_low_sar":  resp.confidence_low_sar,
                "confidence_high_sar": resp.confidence_high_sar,
                "district_ar":         resp.district_ar,
                "property_type":       resp.property_type,
                "area_sqm":            resp.area_sqm,
            })
        except Exception as e:
            results.append({"index": i, "error": _public_error(e)})

    return {"count": len(results), "results": results}


# ── Riyadh analytics stats cache ─────────────────────────────────────
_riyadh_stats_cache: dict | None = None
_riyadh_stats_building: bool = False

def _build_riyadh_stats() -> dict:
    """Precompute Riyadh analytics stats from features_riyadh.csv — pure Polars."""
    _csv = os.path.join(BASE, "data", "processed", "features_riyadh.csv")
    if not os.path.exists(_csv):
        return {}
    df = pl.read_csv(_csv, encoding="utf-8-sig")

    # Overview
    overview = {
        "total_rows":       int(len(df)),
        "districts":        int(df["district_ar"].n_unique()),
        "year_range":       f"{int(df['sale_year'].min())}–{int(df['sale_year'].max())}",
        "median_price_sqm": round(float(df["sale_price_sar_sqm"].median()), 0),
    }
    # Model metrics from the canonical meta file (were hard-coded to an old model)
    _rm = {}
    try:
        with open(os.path.join(BASE, "models", "riyadh_meta.json"), encoding="utf-8") as _f:
            _rm = json.load(_f)
    except Exception:
        pass
    overview.update({
        "model_r2":     _rm.get("holdout_r2"),
        "model_medape": _rm.get("holdout_medape_pct"),
        "oof_r2":       (_riyadh_accuracy().get("cv_unseen_district") or {}).get("r2"),          # L-43: not the leaky meta OOF
        "oof_medape":   (_riyadh_accuracy().get("cv_unseen_district") or {}).get("medape_pct"),
        "deed_medape":  (_riyadh_accuracy().get("deeds") or {}).get("medape_pct"),
        "cv_no_history_medape": (_riyadh_accuracy().get("cv_no_history") or {}).get("medape_pct"),
    })

    # Price by year
    py = (
        df.group_by("sale_year")
        .agg([
            pl.col("sale_price_sar_sqm").median().alias("median"),
            pl.col("sale_price_sar_sqm").quantile(0.25).alias("q1"),
            pl.col("sale_price_sar_sqm").quantile(0.75).alias("q3"),
        ])
        .sort("sale_year")
    )
    price_by_year = [
        {"year": int(r["sale_year"]), "median": round(float(r["median"]), 0),
         "q1": round(float(r["q1"]), 0), "q3": round(float(r["q3"]), 0)}
        for r in py.iter_rows(named=True)
    ]

    # Price by property type
    type_map = {"is_apartment": "Apartment", "is_villa": "Villa",
                "is_residential_plot": "Residential Plot", "is_building": "Building"}
    price_by_type = []
    for col, label in type_map.items():
        if col in df.columns:
            sub = df.filter(pl.col(col) == 1)["sale_price_sar_sqm"]
            if len(sub) > 5:
                price_by_type.append({
                    "type":   col,
                    "label":  label,
                    "median": round(float(sub.median()), 0),
                    "count":  int(len(sub)),
                })

    # Top 25 districts by median price (min 10 transactions)
    dg = (
        df.group_by("district_ar")
        .agg([
            pl.col("sale_price_sar_sqm").median().alias("median"),
            pl.len().alias("count"),
        ])
        .filter(pl.col("count") >= 10)
        .sort("median", descending=True)
        .head(25)
    )
    top_districts = [
        {"district": str(r["district_ar"]), "median": round(float(r["median"]), 0), "count": int(r["count"])}
        for r in dg.iter_rows(named=True)
    ]

    market_benchmarks: dict = {}   # weerate benchmarks removed 2026-12-18 (compiled partly from Bayut listings)

    return {"overview": overview, "price_by_year": price_by_year,
            "price_by_type": price_by_type, "top_districts": top_districts,
            "market_benchmarks": market_benchmarks}


@app.get("/riyadh/stats", tags=["Riyadh"])
def riyadh_stats():
    """Precomputed Riyadh analytics: overview KPIs, price by year, type breakdown, top districts."""
    global _riyadh_stats_cache, _riyadh_stats_building
    if _riyadh_stats_cache is None and not _riyadh_stats_building:
        _riyadh_stats_building = True
        _riyadh_stats_cache = _build_riyadh_stats()
        _riyadh_stats_building = False
    return _riyadh_stats_cache or {}


@app.post("/predict/riyadh", response_model=RiyadhPredictResponse, tags=["Prediction"])
def predict_riyadh(req: RiyadhPredictRequest):
    """
    Predict the market value of a **Riyadh** property (SAR/m² + total SAR).

    Uses the XGBoost+LightGBM+CatBoost+Ridge stack trained on Saudi open-data
    district-level quarterly transactions (2018–2025 Q3).

    **Required**: latitude, longitude, property_type, area_sqm.
    Spatial features (metro, bus, commercial, QoL POIs, air quality) are auto-computed
    from the coordinates. Year/quarter default to the current period.
    """
    if not _riyadh_spatial:
        raise HTTPException(status_code=503, detail="Riyadh spatial data not loaded.")
    if not _scorer:
        raise HTTPException(status_code=503, detail="Riyadh model not loaded.")
    if not hasattr(_scorer, "predict_riyadh"):
        raise HTTPException(status_code=503, detail="Riyadh scorer not available.")

    # Default year/quarter to current; cap the year at the last training year (the year before the holdout cutoff,
    # riyadh_meta holdout_cutoff_quarter_id: 20261 -> 2025), the latest year the trees have seen
    import datetime as _dt
    now = _dt.datetime.now()
    _cut = int((_scorer._riyadh_meta or {}).get("holdout_cutoff_quarter_id") or 20261)
    year    = min(req.year or now.year, _cut // 10 - (_cut % 10 == 1))
    quarter = req.quarter or ((now.month - 1) // 3 + 1)

    # Build feature row
    try:
        feat_dict = _riyadh_spatial.predict_features(
            lat=req.latitude, lon=req.longitude,
            property_type=req.property_type,
            year=year, quarter=quarter,
        )
    except Exception as e:
        _log.exception("Riyadh feature build failed")
        raise HTTPException(status_code=500, detail="Feature build failed.") from e

    # Resolve district name (needed for v2 feature maps)
    district_ar = None
    if (_riyadh_spatial._district_centroid_tree is not None
            and _riyadh_spatial._district_names):
        district_ar = _riyadh_spatial._district_names[_riyadh_spatial.district_index(req.latitude, req.longitude)]

    # v18: REI and district_type_encoded as training had them (REI: latest GASTAT quarter before today's)
    _riyadh_spatial.apply_training_consistent(feat_dict, _scorer._riyadh_meta if _scorer else {}, district_ar,
                                              req.property_type, now.year * 10 + (now.month - 1) // 3 + 1)

    _lag_stale = None                                  # L-30: last quarter label when the district x type lag is stale
    _lag_missing = False                               # L-31: no district x type lag (city fallback)
    # ── Inject v2 features (look-back + OOF encodings) ────────
    # Maps are stored in riyadh_stack.pkl at training time.
    if _scorer and _scorer._riyadh_stack:
        _rs = _scorer._riyadh_stack
        _lb_map      = _rs.get("district_lookback_map",     {})
        _lb_apt_map  = _rs.get("district_lookback_apt_map", {})
        _city_lb     = float(_rs.get("city_lookback_mean",    8.1))
        _city_lb_apt = float(_rs.get("city_lookback_apt_mean", 8.1))
        _enc_map     = _rs.get("district_enc_map",           {})
        _enc_gm      = float(_rs.get("district_enc_global",  8.1))
        _apt_enc_map = _rs.get("district_apt_enc_map",       {})
        _apt_enc_gm  = float(_rs.get("district_apt_enc_global", 8.1))
        d = district_ar
        feat_dict["district_lookback_mean"]     = float(_lb_map.get(d, _city_lb))      if d else _city_lb
        feat_dict["district_lookback_apt_mean"] = float(_lb_apt_map.get(d, _city_lb_apt)) if d else _city_lb_apt
        feat_dict["city_quarter_mean"]          = _city_lb
        feat_dict["district_enc_oof"]           = float(_enc_map.get(d, _enc_gm))      if d else _enc_gm
        feat_dict["district_apt_enc_oof"]       = float(_apt_enc_map.get(d, _apt_enc_gm)) if d else _apt_enc_gm
        # v4 temporal lag features
        _lag_map  = _rs.get("district_lag_map",   {})
        _city_lg1 = float(_rs.get("city_lag1_median", 5000.0))
        _city_lg2 = float(_rs.get("city_lag2_median", 4800.0))
        _dlags    = _lag_map.get(d, {}) if d else {}
        feat_dict["district_lag1q_median_psqm"] = float(_dlags.get("lag1", _city_lg1))
        feat_dict["district_lag2q_median_psqm"] = float(_dlags.get("lag2", _city_lg2))
        feat_dict["district_lag_momentum"]      = float(_dlags.get("momentum", _city_lg1 - _city_lg2))
        # v8: type-matched REI (rei_type_idx)
        _rei_lu   = _scorer._riyadh_meta.get("rei_type_idx_lookup", {})
        _rei_lat  = _scorer._riyadh_meta.get("rei_type_idx_latest", {})
        _ptype_key = (
            "apartment"        if req.property_type in ("apartment", "شقة") else
            "villa"            if req.property_type in ("villa", "فيلا") else
            "residential_plot" if req.property_type in ("residential_plot", "قطعة أرض-سكنى") else
            "building"         if req.property_type in ("building", "عمارة") else
            "apartment"
        )
        _qid_str = str(year * 10 + quarter)
        if _qid_str in _rei_lu and _ptype_key in _rei_lu[_qid_str]:
            feat_dict["rei_type_idx"] = float(_rei_lu[_qid_str][_ptype_key])
        elif _ptype_key in _rei_lat:
            feat_dict["rei_type_idx"] = float(_rei_lat[_ptype_key])
        else:
            feat_dict["rei_type_idx"] = 100.0

        # v9: hub distances from district centroid
        import math as _math
        _HUBS_V9 = {
            "kafd":       (24.771, 46.637),
            "old_city":   (24.690, 46.722),
            "industrial": (24.620, 46.873),
            "airport":    (24.957, 46.699),
        }
        _dlat = feat_dict.get("district_lat", 24.7136)
        _dlon = feat_dict.get("district_lon", 46.6753)
        for _hub, (_hlat, _hlon) in _HUBS_V9.items():
            _d = _math.sqrt((_dlat - _hlat) ** 2 + (_dlon - _hlon) ** 2) * 111_000.0
            feat_dict[f"dist_{_hub}_m"]     = _d
            feat_dict[f"log_dist_{_hub}_m"] = _math.log1p(_d)

        # v10: metro + bus transit features from district lookup
        # (predict_features() strips district_ar from feat_dict — use the
        # resolved variable, else the lookup always misses → 5 km fallback)
        _metro_lu = _scorer._riyadh_meta.get("metro_district_lookup", {})
        _district_ar = district_ar or ""
        _metro_entry = _metro_lu.get(_district_ar, {})
        _dm = _metro_entry.get("dist_metro_m", 5000.0)  # default 5km (outside metro reach)
        feat_dict["dist_metro_m"]       = _dm
        feat_dict["log_dist_metro_m"]   = _math.log1p(_dm)
        feat_dict["metro_500m"]         = int(_dm < 500)
        feat_dict["metro_1km"]          = int(_dm < 1000)
        feat_dict["nearest_metro_line"] = int(_metro_entry.get("nearest_metro_line", 0))
        feat_dict["bus_stops_500m"]     = int(_metro_entry.get("bus_stops_500m", 0))

        # v11: type-stratified lag + price std
        _dtlag_map   = _scorer._riyadh_meta.get("district_type_lag_map", {})
        _city_dt_fb  = _scorer._riyadh_meta.get("city_type_lag_fallback", {})
        _global_std  = float(_scorer._riyadh_meta.get("district_lag1q_std_global", 2000.0))
        _pt_short    = (
            "apt"   if _ptype_key == "apartment"        else
            "villa" if _ptype_key == "villa"             else
            "plot"  if _ptype_key == "residential_plot"  else
            "bldg"  if _ptype_key == "building"          else "apt"
        )
        _dt_key   = f"{_district_ar}|{_pt_short}"
        _dt_entry = _dtlag_map.get(_dt_key, {})
        _lag_stale = _riyadh_lag_staleness(_dt_entry, _dtlag_map)
        # L-31: no cell at all -> city-wide type price; point-in-time buildings 32.9 vs 25.5% MedAPE, coverage 69%
        _lag_missing = bool(_district_ar) and bool(_dtlag_map) and not _dt_entry
        if _lag_missing and _pt_short in _RIYADH_RATIO_FILL_TYPES:      # L-32: still warned, still wide
            _dt_entry = _riyadh_type_ratio_fill(_district_ar, _pt_short, _dtlag_map) or {}
        _fb_city  = _city_dt_fb.get(_pt_short, {"lag1": float(_city_lg1), "std1": _global_std})
        feat_dict["district_type_lag1q_psqm"] = float(_dt_entry.get("lag1", _fb_city["lag1"]))
        feat_dict["district_type_lag2q_psqm"] = float(_dt_entry.get("lag2", _fb_city["lag1"]))
        feat_dict["district_lag1q_std_psqm"]  = float(_dt_entry.get("std1", _fb_city.get("std1", _global_std)))
        if _pt_short == "plot" and getattr(_scorer, "_riyadh_stack_plots", None) is not None:
            feat_dict.update(_riyadh_timeadj_plot(_district_ar, _dtlag_map))

    # Predict (SAR/sqm, log-space)
    try:
        result = _scorer.predict_riyadh(**feat_dict)
    except Exception as e:
        _log.exception("Riyadh prediction failed")
        raise HTTPException(status_code=500, detail="Riyadh prediction failed.") from e

    psqm  = result["predicted_price_sqm"]
    psqm  = int(round(psqm))
    _riy_base, _riy_drivers = _shap_in_currency(
        [dict(d) for d in result.get("top_drivers", [])], float(psqm),
        result.get("shap_total_log"), scale=float(req.area_sqm))
    # Size adjustment (scripts/serving_fits/fit_riyadh_size_adjustment.py): the model prices a district x type median;
    # per-m2 prices fall with size. Shown as its own driver so base + contributions still add up.
    _ptype_en = {"شقة": "apartment", "فيلا": "villa", "قطعة أرض-سكنى": "residential_plot", "عمارة": "building"}.get(
        req.property_type, req.property_type)
    _size_log = _riyadh_size_log(_ptype_en, float(req.area_sqm))
    if _size_log:
        _raw_total = psqm * float(req.area_sqm)
        psqm = int(round(psqm * float(np.exp(_size_log))))
        _riy_drivers = sorted(_riy_drivers + [{
            "feature": "size_adjustment", "value": float(req.area_sqm), "impact": round(_size_log, 6),
            "direction": "positive" if _size_log > 0 else "negative",
            "description": "Property size vs typical (per-m² price falls with size)",
            "contribution": round(psqm * float(req.area_sqm) - _raw_total)}],
            key=lambda d: -abs(float(d.get("impact", 0))))
    # GASTAT Riyadh index roll-forward (research_notes/riyadh_repi_2026-12): the open deed lags end at the lag map's
    # quarter; the price moves with the Riyadh-region index from there to the latest published quarter before today.
    _idx_log = _riyadh_index_log(now.year * 10 + (now.month - 1) // 3 + 1)
    if _idx_log:
        _pre_total = psqm * float(req.area_sqm)
        psqm = int(round(psqm * float(np.exp(_idx_log))))
        if abs(_idx_log) >= 0.001:
            _riy_drivers = sorted(_riy_drivers + [{
                "feature": "riyadh_index_rollforward", "value": round(float(np.exp(_idx_log)), 4), "impact": round(_idx_log, 6),
                "direction": "positive" if _idx_log > 0 else "negative",
                "description": "GASTAT Riyadh price index since the last open deeds",
                "contribution": round(psqm * float(req.area_sqm) - _pre_total)}],
                key=lambda d: -abs(float(d.get("impact", 0))))
    total = int(round(psqm * req.area_sqm))

    # District-adaptive confidence: per-district MedAPE of single 2026 deeds (district_medape, >= 20 deeds).
    # Other districts fall back to the single-deed MedAPE of the type, not the holdout's district-cell MedAPE
    # (15.6%), which measures cell medians, not one property (riyadh_accuracy.json).
    _ptype_deed = {"شقة": "apartment", "قطعة أرض-سكنى": "residential_plot"}.get(req.property_type, req.property_type)
    global_medape = _riyadh_deed_medape(_ptype_deed) or result["medape_pct"]
    district_medape_tbl = {}
    if _scorer and hasattr(_scorer, '_riyadh_meta'):
        district_medape_tbl = _scorer._riyadh_meta.get("district_medape", {})
    raw_district_medape = district_medape_tbl.get(district_ar, global_medape) if district_ar else global_medape
    # Cap at 50%, floor at 10% to avoid absurd intervals
    conf_medape = float(max(10.0, min(50.0, raw_district_medape)))
    medape_frac = conf_medape / 100.0

    # Confidence range: conformal (calibrated coverage) when fitted, else the legacy ±MedAPE band
    _ptype_ci = {"شقة": "apartment", "فيلا": "villa", "قطعة أرض-سكنى": "residential_plot", "عمارة": "building"}.get(
        req.property_type, req.property_type if req.property_type in ("apartment", "villa", "residential_plot", "building") else "apartment")
    _ci = _riyadh_interval(psqm, _ptype_ci, stale=bool(_lag_stale) or _lag_missing, district=district_ar)
    lo_sqm, hi_sqm = (_ci[0], _ci[1]) if _ci else (psqm * (1 - medape_frac), psqm * (1 + medape_frac))

    return RiyadhPredictResponse(
        predicted_price_sqm  = psqm,
        predicted_total_sar  = total,
        confidence_low_sqm   = int(lo_sqm),
        confidence_high_sqm  = int(hi_sqm),
        confidence_low_sar   = int(lo_sqm * req.area_sqm),
        confidence_high_sar  = int(hi_sqm * req.area_sqm),
        interval_level       = _ci[2] if _ci else None,
        interval_method      = _ci[3] if _ci else "±district MedAPE (uncalibrated)",
        confidence_width     = round(_ci[4], 4) if _ci else None,
        valuation_warnings   = (["RIYADH_STALE_DISTRICT"] if _lag_stale else
                                ["RIYADH_NO_DISTRICT_TYPE"] if _lag_missing else []) + _riyadh_size_warning(
                                    _ptype_en, float(req.area_sqm)),
        district_data_quarter = _lag_stale,
        area_sqm             = req.area_sqm,
        property_type        = req.property_type,
        district_ar          = district_ar,
        model                = result.get("model", "riyadh_stack_v1"),
        r2_test              = result.get("r2_test", 0.675),
        # no villa deals in the 2026 holdout: the district/global error describes other types, so none is shown
        medape_pct           = None if req.property_type in ("villa", "فيلا") else round(conf_medape, 2),
        spatial_features     = {k: round(v, 3) if isinstance(v, float) else v
                                 for k, v in feat_dict.items()
                                 if k in ("dist_metro_m", "metro_stations_1km",
                                          "dist_bus_m", "bus_stops_500m",
                                          "commercial_count_1km", "dist_mosque_m",
                                          "dist_mall_m", "dist_school_m",
                                          "dist_hospital_m", "dist_park_m",
                                          "air_quality_score",
                                          "riyadh_connectivity_score",
                                          # New QoL POIs (v3 model features)
                                          "dist_pharmacy_m", "pharmacy_count_500m",
                                          "dist_gym_m", "gym_count_500m",
                                          "dist_coffee_m", "coffee_count_500m",
                                          "dist_clinic_m", "clinic_count_500m",
                                          "dist_university_m", "university_count_500m",
                                          "dist_supermarket_m", "supermarket_count_500m",
                                          "dist_cinema_m", "cinema_count_500m",
                                          "dist_sports_m", "sports_count_500m",
                                          # Batch-2 display-only POIs
                                          "dist_restaurant_m", "restaurant_count_500m",
                                          "dist_library_m", "library_count_500m",
                                          "dist_atm_m", "atm_count_500m",
                                          "dist_kindergarten_m", "kindergarten_count_500m",
                                          "dist_swimming_pool_m", "swimming_pool_count_500m",
                                          # v10 metro features
                                          "dist_metro_m", "log_dist_metro_m",
                                          "metro_500m", "metro_1km",
                                          "nearest_metro_line", "bus_stops_500m")},
        top_drivers          = _riy_drivers,
        shap_base_value      = _riy_base,
    )


_NYC_CALIBRATION: dict = {}


def _nyc_calibrate(result: dict, borough: int, bldgclass: str) -> None:
    """Market calibration e^c (scripts/serving_fits/fit_nyc_market_calibration.py): borough x class-letter
    log-offset fitted on unseen 2026 sales, shrunk for small groups. Scales price and range."""
    if "off" not in _NYC_CALIBRATION:
        path = os.path.join(BASE, "data", "processed", "nyc_market_calibration.json")
        doc = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        _NYC_CALIBRATION.update(off=doc.get("offsets", {}), mf=set(doc.get("mf_classes", [])),
                                mfb=set(doc.get("mf_boroughs", [])))
    cls = (bldgclass or " ").upper()
    grp = "MF" if cls[:2] in _NYC_CALIBRATION["mf"] and int(borough) in _NYC_CALIBRATION["mfb"] else cls[0]
    c = float(_NYC_CALIBRATION["off"].get(f"{borough}|{grp}", 0.0))
    result["market_calibration"] = round(float(np.exp(c)), 4)
    if c:
        f = float(np.exp(c))
        for k in ("predicted_price", "confidence_low", "confidence_high"):
            if result.get(k) is not None:
                result[k] = int(round(result[k] * f))


_CONFORMAL: dict = {}


def _conformal(city: str):
    """Fitted interval table (models/conformal.py, scripts/fit_conformal_{city}.py); None if absent."""
    if city not in _CONFORMAL:
        from models.conformal import ConformalIntervals
        path = os.path.join(BASE, "data", "processed", f"conformal_{city}.json")
        _CONFORMAL[city] = ConformalIntervals(path) if os.path.exists(path) else None
    return _CONFORMAL[city]


def _nyc_interval(price: float, borough: int):
    ci = _conformal("nyc")
    if ci is None:
        return None
    lo, hi = ci.interval(price, f"{borough}|{_tier(price, ci.meta['tiers'])}")
    return lo, hi, ci.meta["level"], ci.meta["method"]


def _tier(value: float, tiers) -> str:
    return next(name for lo, hi, name in tiers if value >= lo and (hi is None or value < hi))


_RIYADH_SIZE: dict = {}


# Sizes the open deeds barely cover (research_notes/monotone_2026-12): point-in-time 2026 deeds, served hybrid
# recipe, 3 seeds: apartments < 40 m2 MedAPE 52.7% (18 deeds, priced 26% low) vs 25.8% for all apartments; plots
# >= 2,000 m2 41.0% (42 deeds) vs 22.8%. The price is unchanged; the warning reads the result as low confidence.
RIYADH_SMALL_APARTMENT_SQM = 40
RIYADH_LARGE_PLOT_SQM = 2000


def _riyadh_size_warning(ptype: str, area: float) -> list:
    if ptype == "apartment" and 0 < area < RIYADH_SMALL_APARTMENT_SQM:
        return ["SMALL_APARTMENT"]
    if ptype == "residential_plot" and area >= RIYADH_LARGE_PLOT_SQM:
        return ["RIYADH_LARGE_PLOT"]
    return []


def _riyadh_size_log(ptype: str, area: float) -> float:
    """log size factor b*clip(log(area/a0)) + c per type; 0 if no fit (villas) or no table."""
    if "par" not in _RIYADH_SIZE:
        path = os.path.join(BASE, "data", "processed", "riyadh_size_adjustment.json")
        doc = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        _RIYADH_SIZE.update(par=doc.get("types", {}), clip=doc.get("clip", 1.5))
    p = _RIYADH_SIZE["par"].get(ptype)
    if not p or not area or area <= 0:
        return 0.0
    x = float(np.clip(np.log(area) - p["log_a0"], -_RIYADH_SIZE["clip"], _RIYADH_SIZE["clip"]))
    return p["slope"] * x + p["intercept"]


_RIYADH_TA: dict = {}


def _ta_key(s) -> str:
    """District key of the time-adjusted table (= training/train_riyadh_stack.py `_tk`)."""
    s = re.sub(r"^\s*حي\s*/?\s*", "", str(s or "").strip())
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    s = re.sub(r"[\u064B-\u0652]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _riyadh_timeadj_plot(district: str, lag_map: dict) -> dict:
    """Time-adjusted district plot price for the plots model (data/processed/riyadh_timeadj_plots.json ←
    build_riyadh_timeadj_plots.py; leakage-checked, values of quarter q use quarters before q). Reads the quarter after
    the lag map's latest cell quarter, the pairing the model was scored on point in time; a district without a row
    gets the features missing (0), as in training."""
    if "doc" not in _RIYADH_TA:
        path = os.path.join(BASE, "data", "processed", "riyadh_timeadj_plots.json")
        _RIYADH_TA["doc"] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    doc = _RIYADH_TA["doc"]
    cols = doc.get("columns", [])
    latest = max((v.get("quarter") or 0 for v in lag_map.values()), default=0)
    q = latest + 1 if latest % 10 < 4 else (latest // 10 + 1) * 10 + 1
    row = (doc.get("quarters", {}).get(str(q)) or {}).get(_ta_key(district)) if latest else None
    out = {c: (0.0 if row is None or row[i] is None else float(row[i])) for i, c in enumerate(cols)}
    tp = out.get("ta_timeadj_psqm", 0.0)
    out["log_ta_timeadj_psqm"] = float(np.log(tp)) if tp > 0 else 0.0
    return out


_RIYADH_ACCURACY: dict = {}


def _riyadh_accuracy() -> dict:
    """What each Riyadh accuracy figure measures (data/processed/riyadh_accuracy.json ←
    scripts/serving_fits/build_riyadh_accuracy.py): single deeds, holdout cells, CV with and without the district's price history (L-43)."""
    if "doc" not in _RIYADH_ACCURACY:
        path = os.path.join(BASE, "data", "processed", "riyadh_accuracy.json")
        _RIYADH_ACCURACY["doc"] = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return _RIYADH_ACCURACY["doc"]


def _riyadh_deed_medape(ptype: str):
    """Typical error of one deed of this type (2026 MOJ deeds, as served); None without the table."""
    d = _riyadh_accuracy().get("deeds") or {}
    return (d.get("by_type", {}).get(ptype) or {}).get("medape_pct") or d.get("medape_pct")


_RIYADH_INDEX: dict = {}


def _riyadh_index_log(today_qid: int) -> float:
    """log(index(latest published quarter before today) / index(lag map's last quarter)), GASTAT Riyadh region
    (data/processed/riyadh_index_rollforward.json <- scripts/serving_fits/build_riyadh_index_rollforward.py).
    0 without a table, or when no quarter newer than the lags has been published."""
    if "series" not in _RIYADH_INDEX:
        path = os.path.join(BASE, "data", "processed", "riyadh_index_rollforward.json")
        doc = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        _RIYADH_INDEX["series"] = {int(q): float(v) for q, v in doc.get("riyadh_region", {}).items()}
    ser = _RIYADH_INDEX["series"]
    lag_q = (_scorer._riyadh_meta or {}).get("serving_lags_asof_quarter") if _scorer else None
    pub = max((q for q in ser if q < today_qid), default=None)
    if not ser or lag_q is None or pub is None or pub <= int(lag_q) or int(lag_q) not in ser:
        return 0.0
    return float(np.log(ser[pub] / ser[int(lag_q)]))


_RIYADH_LABEL_BY_TIER = {"residential_plot"}

# L-30: a district x type lag more than 2 quarters older than the map's newest quarter, or no cell at all
# (L-31), gets a wider range and a warning; the price is unchanged. v17 (open data only): the newest cells
# are MOJ deed cells (2026 Q2, apartments and plots only); villas and buildings have no MOJ type, so their
# cells end with REGA (2025 Q3 or earlier) and are always flagged. Factors from MOJ deeds 2026 Q1-Q2 (point
# in time, served size adjustment, v17 table): the 80% quantile of |log err| / served half-width on flagged
# deeds: apartments 1.30 (80 deeds; 1.20 for 57 no-cell deeds), plots 1.50 (111). Villas and buildings have
# no typed deeds and take the smaller measured factor. (v16's factors were fitted on Suhail deals: dropped.)
# L-46: apartments and plots now have a calibrated "stale" range group (conformal_riyadh.json), so the factor
# applies only to villas and buildings (no typed deeds) or to a table without district dispersion groups.
_RIYADH_STALE_RANGE_FACTOR = {"apartment": 1.30, "building": 1.30, "residential_plot": 1.50, "villa": 1.30}
_RIYADH_STALE_AFTER_Q = 2          # a cell is stale when its last quarter is > 2 quarters before the map's latest


# L-32: a plot with no district plot price used the city-wide plot price (sold 87% above it, point in time).
# The district's other-type lags x the city median plot/other ratio: 86.6 -> 60.0% MedAPE on the same 60
# deals, 11 of 15 districts better, every quarter. Apartments got worse (45.8 -> 70.6%, n=13) and buildings
# barely moved (33.1 -> 32.4%, 6% of deals changed), so only plots use it.
_RIYADH_RATIO_FILL_TYPES = {"plot"}
_RIYADH_LAG_TYPES = ("apt", "villa", "plot", "bldg")
_ratio_cache: dict = {}


def _riyadh_type_ratios(lag_map: dict) -> dict:
    key = (id(lag_map), len(lag_map))
    if key not in _ratio_cache:
        ds = {k.rsplit("|", 1)[0] for k in lag_map}
        out = {}
        for t in _RIYADH_LAG_TYPES:
            for o in _RIYADH_LAG_TYPES:
                r = [lag_map[f"{d}|{t}"]["lag1"] / lag_map[f"{d}|{o}"]["lag1"] for d in ds
                     if o != t and f"{d}|{t}" in lag_map and lag_map.get(f"{d}|{o}", {}).get("lag1")]
                if len(r) >= 10:
                    out[(t, o)] = float(np.median(r))
        _ratio_cache.clear()
        _ratio_cache[key] = out
    return _ratio_cache[key]


def _riyadh_type_ratio_fill(district: str, t: str, lag_map: dict) -> dict | None:
    """District x type lag built from the district's other types x the city median type ratio (L-32)."""
    ratios = _riyadh_type_ratios(lag_map)
    src = [(lag_map[f"{district}|{o}"], ratios[(t, o)]) for o in _RIYADH_LAG_TYPES
           if (t, o) in ratios and f"{district}|{o}" in lag_map]
    if not src:
        return None
    g = lambda k: round(float(np.exp(np.mean([np.log(e.get(k, e["lag1"]) * r) for e, r in src]))), 1)
    return {"lag1": g("lag1"), "lag2": g("lag2"), "std1": src[0][0]["std1"]}


def _riyadh_lag_staleness(entry: dict, lag_map: dict) -> str | None:
    """Quarter label ("2025 Q3", "before 2025") when this district x type lag is stale, else None."""
    if not entry:
        return None                                     # city fallback = latest quarter, not stale
    latest = max((v.get("quarter") or 0 for v in lag_map.values()), default=0)
    q = entry.get("quarter")
    if latest == 0:
        return None
    to_i = lambda x: (x // 10) * 4 + (x % 10)
    if q is not None and to_i(latest) - to_i(int(q)) <= _RIYADH_STALE_AFTER_Q:
        return None
    return f"{q // 10} Q{q % 10}" if q else "before 2025"


def _riyadh_disp_group(ptype: str, district: str | None, disp: dict) -> str:
    """L-46: type x the district's own price dispersion over its last quarters of MOJ deeds (calm d0 .. wide d2;
    'nohist' below min_n deeds). Same rule as fit_conformal_riyadh.disp_bucket."""
    cell = disp["cells"].get(f"{district}|{ptype}") if district else None
    if not cell or cell[0] < disp["min_n"]:
        return f"{ptype}|nohist"
    return f"{ptype}|d{int(np.searchsorted(disp['cuts'][ptype], cell[1], side='right'))}"


def _riyadh_interval(psqm: float, ptype: str, stale: bool = False, district: str | None = None):
    """Conformal range for one Riyadh prediction (calibrated on individual deals); None if no table."""
    ci = _conformal("riyadh")
    if ci is None:
        return None
    disp = ci.meta.get("district_dispersion")
    by_disp = bool(disp) and ptype in disp["cuts"]
    if by_disp:          # L-46: stale deeds have their own calibrated group, so no stale factor on top
        group, f = (f"{ptype}|stale", 1.0) if stale else (_riyadh_disp_group(ptype, district, disp), 1.0)
    else:
        group = f"{ptype}|{_tier(psqm, ci.meta['tiers'])}"
        f = _RIYADH_STALE_RANGE_FACTOR.get(ptype, 1.25) if stale else 1.0
    q_range = ci.q(group) * f
    lo, hi = psqm * float(np.exp(-q_range)), psqm * float(np.exp(q_range))
    # Width the confidence label reads (L-28): price tiers only split real error for plots (cheap plots
    # 41-49% vs 17-18% out of time); for the other types the tiers straddled the label cut-off with no
    # error difference, so their label uses the type-level width. The displayed range is unchanged.
    # L-46: apartments and plots are grouped by district dispersion, which splits real error for both (Q2 2026:
    # medium 16.7 / 18.3% vs low 35.0 / 34.0% MedAPE), so their label reads the group width.
    q = ci.q(group if by_disp or ptype in _RIYADH_LABEL_BY_TIER else ptype) * f
    return lo, hi, ci.meta["level"], ci.meta["method"], float(2 * np.sinh(q))


@app.get("/nearby", tags=["Reference"])
def nearby_sales(lat: float, lon: float, radius_m: int = 800, limit: int = 8):
    """
    Return up to `limit` recent property sales within `radius_m` metres of (lat, lon).
    Falls back to the nearest `limit` sales if none found within radius.
    """
    if _nearby_df is None or _nearby_tree is None:
        raise HTTPException(status_code=503, detail="Nearby index not loaded.")
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        raise HTTPException(status_code=422, detail="Invalid coordinates.")

    limit = min(max(1, limit), 100)
    radius_m = min(max(1, radius_m), 5_000)     # a 5 km circle already holds thousands of NYC sales

    # Search within radius (degree approximation: 1° ≈ 111 km)
    radius_deg = radius_m / 111_000.0
    idxs = _nearby_tree.query_ball_point([lat, lon], radius_deg)

    if not idxs:
        # Fallback: return nearest regardless of distance
        k = min(limit, len(_nearby_df))
        _, idxs = _nearby_tree.query([lat, lon], k=k)
        idxs = idxs.tolist() if hasattr(idxs, 'tolist') else list(idxs)

    subset = (
        _nearby_df[idxs]
        .with_columns(
            (((pl.col("latitude") - lat) ** 2 + (pl.col("longitude") - lon) ** 2) ** 0.5)
            .alias("_dist_deg")
        )
        .with_columns(
            (pl.col("_dist_deg") * 111_000).round(0).cast(pl.Int64).alias("distance_m")
        )
        .sort("_dist_deg")
        .head(limit)
    )

    nearby = []
    for row in subset.iter_rows(named=True):
        nearby.append({
            "address":          str(row.get("address") or "")[:80],
            "sale_price":       int(row["sale_price"]),
            "bldgclass":        str(row.get("bldgclass") or ""),
            "gross_square_feet":int(row.get("gross_square_feet") or 0),
            "building_age":     int(row.get("building_age") or 0),
            "sale_date":        str(row.get("sale_date") or "")[:10],
            "distance_m":       int(row["distance_m"]),
            "latitude":         float(row["latitude"]),
            "longitude":        float(row["longitude"]),
        })

    return {"count": len(nearby), "nearby": nearby}


@app.get("/sales/tile", tags=["Reference"])
def sales_tile(tx: int, ty: int):
    """
    Return pre-baked sales for a 5.5-km map tile (tx, ty).
    All tiles are computed at startup — response is O(1) dict lookup.
    """
    return {"sales": _sales_tiles.get((tx, ty), [])}


@app.get("/sales/bbox", tags=["Reference"])
def sales_bbox(
    min_lat: float, max_lat: float,
    min_lon: float, max_lon: float,
    limit: int = 200,
):
    """
    Return up to `limit` sales within a lat/lon bounding box, spatially sampled
    to give even coverage across the viewport. Used by the map bubble layer.
    """
    if _nearby_df is None:
        raise HTTPException(status_code=503, detail="Nearby index not loaded.")

    limit = min(max(1, limit), 500)

    subset = _nearby_df.filter(
        (pl.col("latitude")  >= min_lat) & (pl.col("latitude")  <= max_lat) &
        (pl.col("longitude") >= min_lon) & (pl.col("longitude") <= max_lon)
    )

    if len(subset) == 0:
        return {"count": 0, "sales": []}

    # Spatially sample: divide bbox into grid cells, pick one per cell
    if len(subset) > limit:
        grid = max(1, int(limit ** 0.5))          # e.g. limit=200 → 14×14 grid
        lat_step = (max_lat - min_lat) / grid
        lon_step = (max_lon - min_lon) / grid
        subset = (
            subset
            .with_columns([
                ((pl.col("latitude")  - min_lat) / lat_step).cast(pl.Int32).clip(0, grid - 1).alias("_gc"),
                ((pl.col("longitude") - min_lon) / lon_step).cast(pl.Int32).clip(0, grid - 1).alias("_gr"),
            ])
            .with_columns((pl.col("_gc") * grid + pl.col("_gr")).alias("_cell"))
            .sort("sale_date", descending=True)
            .unique(subset=["_cell"], keep="first")
            .drop(["_gc", "_gr", "_cell"])
        )

    _BBOX_COLS = [c for c in ["latitude","longitude","sale_price","address",
                               "bldgclass","gross_square_feet","sale_date"] if c in subset.columns]
    sales = []
    for row in subset.select(_BBOX_COLS).iter_rows(named=True):
        if not row.get("latitude") or not row.get("longitude"):
            continue
        sales.append({
            "latitude":         float(row["latitude"]),
            "longitude":        float(row["longitude"]),
            "sale_price":       int(row.get("sale_price") or 0),
            "address":          str(row.get("address") or ""),
            "bldgclass":        str(row.get("bldgclass") or ""),
            "gross_square_feet":int(row.get("gross_square_feet") or 0),
            "sale_date":        str(row.get("sale_date") or "")[:10],
        })

    return {"count": len(sales), "sales": sales}


@app.get("/market/comps", tags=["Reference"])
async def market_comps(lat: float, lon: float):
    """
    Fetch recent comparable sales from NYC DOF (official records) for the
    zip code nearest the given coordinates.
    - Nominatim + DOF calls run concurrently via asyncio.gather
    - Results cached 24 h per zip code (in-process dict)
    """
    import statistics

    # NYC only: every new point costs an outside call (Nominatim, NYC Open Data), so nothing else gets that far
    if not (NYC_BOUNDS[0] <= lat <= NYC_BOUNDS[1] and NYC_BOUNDS[2] <= lon <= NYC_BOUNDS[3]):
        raise HTTPException(status_code=422, detail="Coordinates must be inside New York City.")

    # ── Step 1: reverse-geocode (async) ──────────────────────────────
    geo_key  = (round(lat, 3), round(lon, 3))   # ~100 m grid
    zip_code = _zip_cache.get(geo_key, "")
    if not zip_code:
        try:
            async with _httpx.AsyncClient() as client:
                geo_r = await client.get(
                    "https://nominatim.openstreetmap.org/reverse",
                    params={"lat": lat, "lon": lon, "format": "json"},
                    headers={"User-Agent": "THAMAN-BSc-PropTech/1.0"},
                    timeout=6,
                )
            m = _ZIP_RE.match(str(geo_r.json().get("address", {}).get("postcode", "")).strip())
            zip_code = m.group(1) if m else ""   # 5 digits only: the ZIP goes into a SoQL $where below
            if zip_code:
                _cache_put(_zip_cache, geo_key, zip_code)
        except Exception:
            pass

    if not zip_code:
        return {"available": False, "reason": "Could not determine zip code for this location."}

    # ── Step 2: cache hit? ────────────────────────────────────────────
    cached = _comps_cache.get(zip_code)
    if cached and (time.time() - cached[1]) < _COMPS_TTL:
        return cached[0]

    # ── Step 3: query NYC DOF — comps (18 mo) + trend (24 mo) in parallel ──
    cutoff_comps = (datetime.datetime.now() - datetime.timedelta(days=548)).strftime("%Y-%m-%d")
    cutoff_trend = (datetime.datetime.now() - datetime.timedelta(days=730)).strftime("%Y-%m-%d")
    rows: list = []
    trend_rows: list = []
    dof_failed = False
    try:
        async with _httpx.AsyncClient() as client:
            comps_task = client.get(
                "https://data.cityofnewyork.us/resource/usep-8jbt.json",
                params={
                    "$where": (f"zip_code='{zip_code}' AND sale_date >= '{cutoff_comps}'"
                               " AND sale_price > '100000'"),
                    "$order": "sale_date DESC",
                    "$limit": 20,
                    "$select": ("address,zip_code,neighborhood,sale_price,sale_date,"
                                "building_class_at_present,gross_square_feet,"
                                "year_built,residential_units"),
                },
                headers={"User-Agent": "THAMAN-BSc-PropTech/1.0"},
                timeout=_DOF_TIMEOUT,
            )
            trend_task = client.get(
                "https://data.cityofnewyork.us/resource/usep-8jbt.json",
                params={
                    "$where": (f"zip_code='{zip_code}' AND sale_date >= '{cutoff_trend}'"
                               " AND sale_price > '100000' AND gross_square_feet > '0'"),
                    "$order": "sale_date ASC",
                    "$limit": 300,
                    "$select": "sale_price,sale_date,gross_square_feet",
                },
                headers={"User-Agent": "THAMAN-BSc-PropTech/1.0"},
                timeout=_DOF_TIMEOUT,
            )
            comps_r, trend_r = await asyncio.gather(comps_task, trend_task, return_exceptions=True)
        dof_failed = isinstance(comps_r, Exception) or not comps_r.is_success
        rows       = comps_r.json() if not dof_failed else []
        trend_rows = trend_r.json() if not isinstance(trend_r, Exception) and trend_r.is_success else []
    except Exception:
        pass

    if not rows:
        if dof_failed:
            # Upstream timeout/error — don't claim the zip has no sales, and don't cache
            return {"available": False,
                    "reason": "NYC sales records service is slow to respond — try again shortly."}
        return {"available": False, "reason": f"No recent sales found in zip code {zip_code}."}

    # ── Step 4: build comps + summary ────────────────────────────────
    comps: list[dict] = []
    prices, psf_list = [], []
    for row in rows[:5]:
        price = int(row.get("sale_price") or 0)
        sqft  = int(row.get("gross_square_feet") or 0)
        psf   = round(price / sqft, 0) if sqft > 0 else None
        prices.append(price)
        if psf:
            psf_list.append(psf)
        comps.append({
            "address":      row.get("address", ""),
            "neighborhood": row.get("neighborhood", ""),
            "sale_price":   price,
            "sale_date":    str(row.get("sale_date", ""))[:10],
            "bldgclass":    row.get("building_class_at_present", ""),
            "sqft":         sqft or None,
            "psf":          psf,
            "year_built":   row.get("year_built"),
        })

    # ── Step 4b: build monthly price trend ───────────────────────────
    monthly: dict[str, list] = {}
    for row in trend_rows:
        d = str(row.get("sale_date", ""))[:7]   # "YYYY-MM"
        if not d or len(d) < 7:
            continue
        price = int(row.get("sale_price") or 0)
        if price > 0:
            monthly.setdefault(d, []).append(price)
    trend = [
        {"month": m, "count": len(ps), "median": int(statistics.median(ps))}
        for m, ps in sorted(monthly.items())
        if len(ps) >= 2
    ]

    result = {
        "available": True,
        "summary": {
            "zip_code":     zip_code,
            "comp_count":   len(comps),
            "median_price": int(statistics.median(prices)) if prices else None,
            "median_psf":   int(statistics.median(psf_list)) if psf_list else None,
            "source":       "NYC Dept of Finance — Official Property Sales Records",
            "source_url":   "https://data.cityofnewyork.us/d/usep-8jbt",
            "period":       f"Last 18 months in zip {zip_code}",
        },
        "comps": comps,
        "trend": trend,
    }

    # ── Step 5: cache and return ──────────────────────────────────────
    _cache_put(_comps_cache, zip_code, (result, time.time()))
    return result


@app.get("/layers/nta", tags=["Reference"])
def nta_layer(request: Request):
    """Return NTA boundary GeoJSON enriched with per-NTA statistics for map choropleth layers."""
    if not _nta_geojson_cache:
        raise HTTPException(status_code=503, detail="NTA layer not available.")
    etag = f'"{_nta_etag}"' if _nta_etag else ""
    if etag and request.headers.get("If-None-Match") == etag:
        return Response(status_code=304)
    hdrs: dict = {"Cache-Control": "public, max-age=3600"}
    if etag:
        hdrs["ETag"] = etag
    return Response(content=_nta_geojson_cache, media_type="application/json", headers=hdrs)


def _build_district_geojson(riyadh_spatial) -> str:
    """
    Build Riyadh district choropleth GeoJSON.
    Priority: polygon file (data/processed/riyadh_district_polygons.geojson) → centroid points fallback.
    """
    import json as _json

    # ── Polygon path (preferred) ──────────────────────────────────────
    poly_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed",
        "riyadh_district_polygons.geojson"
    )
    if os.path.exists(poly_path):
        with open(poly_path, encoding="utf-8") as f:
            return _compact_geojson(_json.load(f))

    # ── Fallback: centroid points from spatial lookup ─────────────────
    district_stats = riyadh_spatial.get_district_stats() if riyadh_spatial else {}
    if not district_stats:
        return ""

    METRIC_COLS = [
        "dist_metro_m", "metro_stations_1km",
        "commercial_count_1km", "hypermarket_count_1km",
        "bus_stops_500m", "no2_nearest_mean", "pm10_nearest_mean",
        "air_quality_score", "rei_residential_qtr_idx",
        "district_median_price_sqm", "district_price_trend_slope",
        "district_commercial_mix", "riyadh_connectivity_score",
    ]

    features = []
    for district_ar, stats in district_stats.items():
        lat = stats.get("district_lat")
        lon = stats.get("district_lon")
        if lat is None or lon is None:
            continue
        props = {"district_ar": district_ar}
        for col in METRIC_COLS:
            v = stats.get(col)
            if v is not None and not (isinstance(v, float) and v != v):
                props[col] = round(float(v), 4)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
            "properties": props,
        })

    return _compact_geojson({"type": "FeatureCollection", "features": features})


@app.get("/layers/district", tags=["Reference"])
def district_layer(request: Request):
    """Return Riyadh district centroid GeoJSON enriched with per-district statistics for map choropleth."""
    if not _district_geojson_cache:
        raise HTTPException(
            status_code=503,
            detail="District layer not available. Run scripts/data_riyadh/riyadh_feature_engineering.py first.",
        )
    etag = f'"{_district_etag}"' if _district_etag else ""
    if etag and request.headers.get("If-None-Match") == etag:
        return Response(status_code=304)
    hdrs: dict = {"Cache-Control": "public, max-age=3600"}
    if etag:
        hdrs["ETag"] = etag
    return Response(content=_district_geojson_cache, media_type="application/json", headers=hdrs)



@app.get("/layers/riyadh-heatmap", tags=["Riyadh"])
def get_riyadh_heatmap():
    """
    Riyadh transaction heatmap: retired 2026-12-18. It was built from Suhail deals, whose terms forbid using
    its data; the open MOJ deeds thin out after 2025 Q1 (Riyadh moved to the Real Estate Registry). Kept as an
    empty layer so older clients do not break.
    """
    return Response(
        content='{"quarters":[],"period":"","districts":[]}',
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/layers/nyc-heatmap", tags=["NYC"])
def get_nyc_heatmap():
    """
    Return NYC NTA-level sales heatmap data.
    NTA centroids + sale count + median $/sqft for last 4 quarters of sales_geocoded.csv.
    Used for the transaction activity bubble overlay on the NYC map.
    """
    if not _nyc_heatmap_cache:
        return Response(
            content='{"quarters":[],"period":"","ntas":[]}',
            media_type="application/json",
            headers={"Cache-Control": "public, max-age=3600"},
        )
    return Response(
        content=_nyc_heatmap_cache,
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=3600"},
    )


# ── v2 unified API: /api/{city}/meta and /api/{city}/predict ─────────────────
from api.unified import build_router  # noqa: E402  (needs the handlers defined above)

app.include_router(build_router(predict, predict_riyadh, lambda: _jeddah))


@app.get("/layers/jeddah-district", tags=["Jeddah"])
def jeddah_district_layer():
    """Jeddah OSM district polygons (ODbL) with median deed SAR/m2 per type over the last 4 quarters (MOJ)."""
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/processed/jeddah_districts.geojson")
    if not os.path.exists(f):
        raise HTTPException(status_code=503, detail="Jeddah district layer not available")
    return FileResponse(f, media_type="application/json", headers={"Cache-Control": "public, max-age=3600"})


from pydantic import BaseModel, ConfigDict, Field  # noqa: E402


class JeddahBatchRow(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    property_type: str = Field(..., max_length=40)
    area_sqm: float


@app.post("/batch/jeddah", tags=["Jeddah"])
def predict_batch_jeddah(requests: list[JeddahBatchRow]):
    """Up to 50 Jeddah properties (apartment | residential_plot), same pipeline as /api/jeddah/predict."""
    from api.unified import UnifiedRequest, predict_jeddah
    if _jeddah is None:
        raise HTTPException(status_code=503, detail="Jeddah model not loaded")
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Batch size limit is 50 properties.")
    results = []
    for i, r in enumerate(requests):
        try:
            p = predict_jeddah(_jeddah, UnifiedRequest(latitude=r.latitude, longitude=r.longitude, property_type=r.property_type,
                                                       values={"area": r.area_sqm}), explain=False)
            results.append({"index": i, **{k: p[k] for k in ("predicted_price_sqm", "predicted_total_sar", "confidence_low_sar",
                                                               "confidence_high_sar", "district_ar", "area_sqm")},
                            "property_type": r.property_type})
        except HTTPException as e:
            results.append({"index": i, "error": str(e.detail)})
    return {"count": len(results), "results": results}

from api.riyadh_market import router as riyadh_market_router  # noqa: E402

app.include_router(riyadh_market_router)
