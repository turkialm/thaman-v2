"""
Riyadh market context endpoints (display only — not model inputs).

  GET /riyadh/district-trend?district=<Arabic name>  yearly median deed SAR/m² for one district
  GET /riyadh/market-index                            GASTAT REPI, Riyadh + KSA by type, quarterly

Data: data/processed/riyadh_market.json ← scripts/data_riyadh/build_riyadh_market_json.py
"""
import json
import os
import re
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query, Response

router = APIRouter(tags=["Riyadh"])
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "riyadh_market.json")
_CACHE = {"Cache-Control": "public, max-age=3600"}


def norm_district(name: str) -> str:
    """Matching key for Arabic district names. Must equal scripts/data_riyadh/build_riyadh_deals.norm (tested)."""
    s = str(name or "").strip()
    s = re.sub(r"^\s*حي\s+", "", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    s = re.sub(r"[ً-ْ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=1)
def _data() -> dict:
    if not os.path.exists(_PATH):
        return {}
    with open(_PATH, encoding="utf-8") as f:
        return json.load(f)


@router.get("/riyadh/district-trend")
def district_trend(response: Response, district: str = Query(..., min_length=1, max_length=80)):
    d = _data()
    if not d:
        raise HTTPException(503, "Riyadh market data not available. Run scripts/data_riyadh/build_riyadh_market_json.py.")
    t = d["district_trends"].get(norm_district(district))
    response.headers.update(_CACHE)
    if t is None:
        return {"available": False, "district": district}
    return {"available": True, "district": t["name_ar"], **{k: t[k] for k in ("years", "median_psqm", "deals", "growth_5y")},
            **d["trends_meta"]}


@router.get("/riyadh/market-index")
def market_index(response: Response):
    d = _data()
    if not d:
        raise HTTPException(503, "Riyadh market data not available. Run scripts/data_riyadh/build_riyadh_market_json.py.")
    response.headers.update(_CACHE)
    return d["index"]
