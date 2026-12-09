"""
fetch_riyadh_district_polygons.py
=================================
Rebuild the geometry of data/processed/riyadh_district_polygons.geojson from
OpenStreetMap, keeping every feature's properties unchanged.

Why: the original file turned each OSM boundary *way* into its own polygon, so
a district whose outer ring is made of 3-4 ways became 3-4 wedge-shaped
triangles (wrong shapes, gaps and overlaps on the map). Here the outer ways of
each relation are stitched into rings (linemerge + polygonize) and inner ways
are cut out as holes.

Afterwards run scripts/data_riyadh/clean_riyadh_district_polygons.py to fill the thin
slivers OSM leaves between neighbouring districts.

Run: python scripts/data_riyadh/fetch_riyadh_district_polygons.py
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from shapely import union_all
from shapely.geometry import LineString, mapping
from shapely.ops import linemerge, polygonize

PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "riyadh_district_polygons.geojson"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
BATCH = 40
MAX_CLOSE_FRAC = 0.10  # close an open ring if the gap is < 10% of its perimeter


def fetch(ids: list[int]) -> list[dict]:
    """Query Overpass, retrying with backoff and falling back to a mirror (public
    instances return 502/504 under load)."""
    q = f"[out:json][timeout:120];relation(id:{','.join(map(str, ids))});out geom;"
    last_err = None
    for attempt in range(6):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
        req = urllib.request.Request(
            url,
            data=urllib.parse.urlencode({"data": q}).encode(),
            headers={"User-Agent": "THAMAN-BSc-project (district boundary rebuild)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.load(r)["elements"]
        except Exception as e:  # HTTP 429/502/504, timeouts
            last_err = e
            print(f"  {url}: {e} — retrying")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Overpass unavailable: {last_err}")


def assemble(rel: dict):
    def rings(role):
        lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]])
                 for m in rel.get("members", [])
                 if m.get("type") == "way" and m.get("role", "outer") == role
                 and len(m.get("geometry", [])) >= 2]
        if not lines:
            return []
        merged = linemerge(lines)
        parts = list(getattr(merged, "geoms", [merged]))
        # Some OSM boundaries don't quite close (gaps of 0-820 m seen on 10-13 km
        # rings — a missing border segment); close them with a straight segment
        # so the ring can be polygonized.
        closed = []
        for p in parts:
            start, end = p.coords[0], p.coords[-1]
            if not p.is_ring and LineString([start, end]).length < MAX_CLOSE_FRAC * p.length:
                p = LineString(list(p.coords) + [start])
            closed.append(p)
        return list(polygonize(closed))

    outer = rings("outer")
    if not outer:
        return None
    geom = union_all(outer)
    inner = rings("inner")
    if inner:
        geom = geom.difference(union_all(inner))
    return geom if geom.is_valid and not geom.is_empty else None


def main():
    gj = json.loads(PATH.read_text(encoding="utf-8"))
    feats = gj["features"]
    ids = [int(f["properties"]["osm_id"]) for f in feats]

    rels: dict[int, dict] = {}
    for i in range(0, len(ids), BATCH):
        for el in fetch(ids[i:i + BATCH]):
            rels[el["id"]] = el
        time.sleep(2)  # be polite to the public Overpass instance

    rebuilt, kept = 0, []
    for f in feats:
        oid = int(f["properties"]["osm_id"])
        geom = assemble(rels[oid]) if oid in rels else None
        if geom is None:
            kept.append(f["properties"].get("name_ar", oid))
            continue
        f["geometry"] = mapping(geom)
        rebuilt += 1

    PATH.write_text(json.dumps(gj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Rebuilt {rebuilt}/{len(feats)} districts from OSM relations")
    if kept:
        print(f"Kept original geometry (relation missing or unassemblable): {kept}")


if __name__ == "__main__":
    main()
