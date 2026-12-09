"""
clean_riyadh_district_polygons.py
=================================
Repair topology of data/processed/riyadh_district_polygons.geojson (OSM-derived)
for the /layers/district choropleth.

OSM's Riyadh district boundaries are drawn independently, which leaves
  - thin sliver gaps between neighbours (white triangles on the map), and
  - small overlaps (double-shaded patches).

This script:
  1. Removes overlaps: each overlapping area is kept by the first district only.
  2. Fills sliver gaps: interior holes of the district union that are thin
     (compactness < 0.3) and small (< 3 km²), or tiny (< 0.1 km²), are merged
     into the neighbour sharing the longest border with them.
Large, compact holes are left alone — they are districts missing from OSM or
non-residential land, and inventing boundaries for them would be wrong.

Properties are untouched. Writes the file in place (original is in git history).
Run: python scripts/data_riyadh/clean_riyadh_district_polygons.py
"""
import json
import math
from pathlib import Path

from shapely import STRtree, union_all
from shapely.geometry import Polygon, mapping, shape
from shapely.validation import make_valid

PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "riyadh_district_polygons.geojson"
KM2_PER_DEG2 = 111.32 * 111.32 * math.cos(math.radians(24.7))
EPS = 1e-6  # ~0.1 m; tolerance for "touching"


def km2(geom) -> float:
    return geom.area * KM2_PER_DEG2


def is_sliver(hole: Polygon) -> bool:
    area = km2(hole)
    compact = 4 * math.pi * hole.area / hole.length ** 2 if hole.length else 0
    return area < 0.1 or (area < 3.0 and compact < 0.3)


def polygonal(geom):
    """Keep only polygon parts (make_valid / difference can emit lines/points)."""
    geom = make_valid(geom)
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if g.geom_type in ("Polygon", "MultiPolygon")]
    return union_all(parts) if parts else geom


def main():
    gj = json.loads(PATH.read_text(encoding="utf-8"))
    feats = gj["features"]
    geoms = [polygonal(shape(f["geometry"])) for f in feats]

    # 1. Overlaps — first district keeps the shared area
    tree = STRtree(geoms)
    n_overlap = 0
    for i in range(len(geoms)):
        for j in tree.query(geoms[i]):
            if j > i and geoms[i].intersection(geoms[j]).area > 0:
                geoms[j] = polygonal(geoms[j].difference(geoms[i]))
                n_overlap += 1

    # 2. Sliver gaps — merge into longest-border neighbour
    union = union_all(geoms)
    holes = [Polygon(r) for poly in getattr(union, "geoms", [union]) for r in poly.interiors]
    slivers = [h for h in holes if is_sliver(h)]
    tree = STRtree(geoms)
    filled = 0
    for h in slivers:
        ring = h.boundary
        best, best_len = None, 0.0
        for k in tree.query(h.buffer(EPS)):
            shared = ring.intersection(geoms[k].buffer(EPS)).length
            if shared > best_len:
                best, best_len = k, shared
        if best is not None:
            geoms[best] = polygonal(union_all([geoms[best], h.buffer(EPS)]))
            filled += 1

    for f, g in zip(feats, geoms):
        f["geometry"] = mapping(g)

    PATH.write_text(json.dumps(gj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    after = union_all(geoms)
    left = [Polygon(r) for poly in getattr(after, "geoms", [after]) for r in poly.interiors]
    print(f"Overlaps resolved: {n_overlap} pairs")
    print(f"Sliver gaps filled: {filled}/{len(slivers)} "
          f"({sum(km2(h) for h in slivers):.2f} km²)")
    print(f"Holes left (large / missing districts): {len(left)} "
          f"({sum(km2(h) for h in left):.1f} km²)")


if __name__ == "__main__":
    main()
