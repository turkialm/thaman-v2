"""Shared helpers for the Riyadh retrain (Dec 2026). No network, no writes outside --out paths."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# City reference point for rings/directions (old centre, Al-Dirah / Masmak area)
CENTRE_LAT, CENTRE_LON = 24.6312, 46.7133
RING_EDGES_KM = [0, 5, 10, 15, 20, 1e9]          # 5 km rings
TYPES = ("plot", "apartment", "built")            # labeller classes (built = villa / residential building / floor / duplex)
MODEL_PTYPE = {"plot": ["plot"], "apartment": ["apt"], "built": ["villa", "bldg"]}

ALIASES = {"الملك عبد الله": "الملك عبدالله", "الملك عبد العزيز": "الملك عبدالعزيز",
           "الملك عبد الرحمن": "الملك عبدالرحمن", "اشبيليا": "إشبيلية", "غبيراء": "غبيرة"}


def norm(name) -> str:
    """Same matching key as scripts/data_riyadh/build_riyadh_deals.py (repo)."""
    s = str(name or "").strip()
    s = re.sub(r"^\s*حي\s*/?\s*", "", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ـ", "")
    s = re.sub(r"[ً-ْ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


ALIAS_KEYS = {norm(k): norm(v) for k, v in ALIASES.items()}


def raw_type_to_class(v) -> str:
    """Map a raw Arabic property-type string to the labeller classes (or '' if unknown)."""
    v = str(v or "")
    if not v or v == "nan":
        return ""
    if "شقة" in v:
        return "apartment"
    if any(k in v for k in ("فيلا", "فيلّا", "دور", "دوبلكس", "مبنى سكني", "بيت", "قصر")) and "تجار" not in v:
        return "built"
    if v.strip() in ("مبنى", "عمارة"):
        return "built"
    if any(k in v for k in ("قطعة أرض", "أرض فضاء", "ارض", "أرض")) and "زراع" not in v:
        return "plot"
    return "other"


def quarter_id(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates, errors="coerce")
    return (d.dt.year * 10 + d.dt.quarter).astype("Int64")


def prev_q(q: int, k: int = 1) -> int:
    y, n = divmod(int(q), 10)
    idx = y * 4 + (n - 1) - k
    return (idx // 4) * 10 + idx % 4 + 1


def q_diff(a: int, b: int) -> int:
    """Number of quarters from b to a (a later)."""
    ya, qa = divmod(int(a), 10)
    yb, qb = divmod(int(b), 10)
    return (ya * 4 + qa) - (yb * 4 + qb)


def region_of(lat, lon):
    """5 km ring × 4 directions around the old centre → 'r{ring}_{N/E/S/W}' (centre ring has no direction)."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    dy = (lat - CENTRE_LAT) * 111.0
    dx = (lon - CENTRE_LON) * 111.0 * np.cos(np.radians(CENTRE_LAT))
    dist = np.hypot(dx, dy)
    ring = np.digitize(dist, RING_EDGES_KM[1:-1])
    ang = (np.degrees(np.arctan2(dy, dx)) + 360) % 360           # 0 = east
    dirn = np.select([(ang >= 45) & (ang < 135), (ang >= 135) & (ang < 225), (ang >= 225) & (ang < 315)],
                     ["N", "W", "S"], "E")
    out = np.where(ring == 0, "r0", np.char.add(np.char.add("r", ring.astype(str)), np.char.add("_", dirn)))
    return np.where(np.isnan(dist), "unknown", out)


def load_rega_sales(folder) -> pd.DataFrame:
    """REGA sales indicators (several header layouts) -> one table.
    Columns: quarter_id, city, district_ar ('' for city-level files), raw_type, label, n_deeds, value, area."""
    import glob
    out = []
    for f in sorted(glob.glob(str(folder) + "/*.csv")):
        d = pd.read_csv(f, encoding="utf-8-sig")
        qcol = next(i for i, c in enumerate(d.columns)
                    if c.strip() == "الربع" and pd.to_numeric(d[c], errors="coerce").notna().all())
        qnum = pd.to_numeric(d.iloc[:, qcol]).astype(int)
        d.columns = [c.strip() for c in d.columns]
        pick = lambda *keys, d=d: next((c for c in d.columns if any(k == c for k in keys)), None)
        typ = pick("نوع العقار", "النوع")
        n = pick("عدد الصكوك", "عدد الصفقات")
        val = next(c for c in d.columns if c.startswith("مجموع سعر") or c.startswith("قيمة الصفقات") or c.startswith("مجموع قيم"))
        area = next(c for c in d.columns if c.startswith("المساحة") or c.startswith("مجموع المساحات"))
        t = pd.DataFrame({
            "quarter_id": d["السنة"].astype(int) * 10 + qnum,
            "city": d["المدينة"].astype(str).str.strip(),
            "district_ar": d["الحي"].astype(str).str.strip() if "الحي" in d else "",
            "raw_type": d[typ].astype(str).str.strip(),
            "use": (d["تصنيف العقار"] if "تصنيف العقار" in d else d["الاستخدام"] if "الاستخدام" in d else
                    d[typ].astype(str).map(lambda v: "تجاري" if "تجار" in v else ("زراعي" if "زراع" in v else "سكني")))
                   .astype(str).str.strip(),
            "n_deeds": pd.to_numeric(d[n], errors="coerce"),
            "value": pd.to_numeric(d[val], errors="coerce"),
            "area": pd.to_numeric(d[area], errors="coerce")})
        out.append(t)
    r = pd.concat(out, ignore_index=True)
    r = r[r.city == "الرياض"].copy()
    r["label"] = r.raw_type.map(raw_type_to_class)
    return r
