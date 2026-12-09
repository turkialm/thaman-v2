// Map: Leaflet inside the isolated .th-map (trap 5), property marker, coverage
// check + red out-of-coverage mask, area lookup. Coverage comes from city meta.
import { mark } from "../shared/ui/logo.js";
import { request } from "./api.js";

const L = window.L;
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const css = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
const WORLD = [[90, -180], [90, 180], [-90, 180], [-90, -180]];

export function createMap(el, onClick) {
  const map = L.map(el, { zoomControl: false, attributionControl: true, preferCanvas: true });
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {   // DECISIONS D1
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>', maxZoom: 19 }).addTo(map);
  map.createPane("coverage");
  Object.assign(map.getPane("coverage").style, { zIndex: 350, pointerEvents: "none" });
  map.on("click", (e) => onClick(e.latlng.lat, e.latlng.lng));
  new ResizeObserver(() => map.invalidateSize({ animate: false })).observe(el);   // panel/sheet/layout changes
  return { map, canvas: L.canvas({ padding: 0.3 }), marker: null, mask: null, geo: new Map() };
}

export function flyTo(m, latlng, zoom) {
  reduced() ? m.map.setView(latlng, zoom, { animate: false }) : m.map.flyTo(latlng, zoom, { duration: 0.9 });
}

export function showCity(m, city, { initial = false } = {}) {
  m.map.setMinZoom(9); m.map.setMaxZoom(18); m.map.setMaxBounds(null);
  initial ? m.map.setView(city.center, city.zoom, { animate: false }) : flyTo(m, city.center, city.zoom);
  const [[s, w], [n, e]] = city.bounds, pad = 0.35;
  setTimeout(() => m.map.setMaxBounds([[s - pad, w - pad], [n + pad, e + pad]]), initial ? 0 : 950);
}

export function placeMarker(m, lat, lon, onDrag, label) {
  if (m.marker) return m.marker.setLatLng([lat, lon]);
  const html = mark({ size: 36, outline: true, title: label }).outerHTML;   // our own static SVG
  m.marker = L.marker([lat, lon], { draggable: true, keyboard: true,
    icon: L.divIcon({ className: "th-pin-marker", html, iconSize: [36, 36], iconAnchor: [18, 34] }) }).addTo(m.map);
  m.marker.on("dragend", (e) => { const p = e.target.getLatLng(); onDrag(p.lat, p.lng); });
}
export function removeMarker(m) { if (m.marker) { m.map.removeLayer(m.marker); m.marker = null; } }

/* ── Area polygons (NTA / district) for coverage + names ────────────── */
function bboxOf(f) {
  let s = 90, w = 180, n = -90, e = -180;
  const walk = (c) => { if (typeof c[0] === "number") { w = Math.min(w, c[0]); e = Math.max(e, c[0]); s = Math.min(s, c[1]); n = Math.max(n, c[1]); } else c.forEach(walk); };
  walk(f.geometry.coordinates);
  return [s, w, n, e];
}
function ringHas(ring, x, y) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i], [xj, yj] = ring[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const polyHas = (p, x, y) => ringHas(p[0], x, y) && !p.slice(1).some((h) => ringHas(h, x, y));
function featureHas(f, lon, lat) {
  const g = f.geometry;
  return g.type === "Polygon" ? polyHas(g.coordinates, lon, lat) : g.type === "MultiPolygon" && g.coordinates.some((p) => polyHas(p, lon, lat));
}

/** Load the city's area polygons once (they double as the choropleth layer). */
export async function loadAreas(m, meta, url) {
  if (!m.geo.has(meta.id)) {
    m.geo.set(meta.id, request(url).then((gj) => ({ gj,
      index: gj.features.filter((f) => f.geometry && f.geometry.type !== "Point").map((f) => ({ bbox: bboxOf(f), f })) })));
  }
  return m.geo.get(meta.id);
}
export async function findArea(m, meta, lat, lon) {
  const g = m.geo.has(meta.id) ? await m.geo.get(meta.id) : null;
  if (!g) return null;
  const hit = g.index.find(({ bbox: [s, w, n, e], f }) => lat >= s && lat <= n && lon >= w && lon <= e && featureHas(f, lon, lat));
  return hit ? hit.f.properties : null;
}

/** City outline GeoJSON, fetched once per city (mask + click check share it). */
function outlineOf(m, meta) {
  m.outlines ??= new Map();
  if (!m.outlines.has(meta.id)) m.outlines.set(meta.id, request(meta.coverage.outline));
  return m.outlines.get(meta.id);
}

/** Trap 7: is (lat, lon) covered? Inside the bbox, the outline (if any) and a polygon (if any). */
export async function covers(m, meta, lat, lon) {
  const [[s, w], [n, e]] = meta.coverage.bbox;
  if (lat < s || lat > n || lon < w || lon > e) return { ok: false };
  if (meta.coverage.outline) {
    const gj = await outlineOf(m, meta).catch(() => null);
    if (gj && !featureHas(gj.geometry ? gj : { geometry: gj }, lon, lat)) return { ok: false };
  }
  const props = await findArea(m, meta, lat, lon);
  if (meta.coverage.polygons && !props) return { ok: false };
  const rp = meta.coverage.region_prop;
  return { ok: true, props, region: rp && props?.[rp] != null ? String(props[rp]) : null };
}

/** Red tint outside coverage + dashed red border (city outline, else bbox). */
export async function drawMask(m, meta) {
  if (m.mask) { m.map.removeLayer(m.mask); m.mask = null; }
  let holes = [];
  if (meta.coverage.outline) {
    try {
      const gj = await outlineOf(m, meta), g = gj.geometry || gj;
      holes = (g.type === "Polygon" ? [g.coordinates] : g.coordinates).map((p) => p[0].map(([x, y]) => [y, x]));
    } catch (_) { holes = []; }
  }
  if (!holes.length) { const [[s, w], [n, e]] = meta.coverage.bbox; holes = [[[s, w], [n, w], [n, e], [s, e]]]; }
  const red = css("--th-neg"), opts = { pane: "coverage", interactive: false };
  m.mask = L.layerGroup([
    L.polygon([WORLD, ...holes], { ...opts, stroke: false, fillColor: red, fillOpacity: 0.22 }),
    ...holes.map((h) => L.polygon(h, { ...opts, color: red, weight: 2, opacity: 0.75, dashArray: "6 5", fill: false })),
  ]).addTo(m.map);
}
