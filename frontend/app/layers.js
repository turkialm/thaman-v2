// Map layers: area overlays (cividis ramp, quantile breaks), legend, activity
// layers, layers menu. Popups/tooltips are DOM nodes (rule 6).
import { h, replace } from "../shared/ui/dom.js";
import { icon } from "../shared/ui/icons.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { money, moneyNode, num, unitLabel } from "../shared/ui/format.js";
import { formatValue } from "../shared/features.js";
import { request } from "./api.js";
import { loadAreas } from "./map.js";

const L = window.L;
const css = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
const RAMP = () => [1, 2, 3, 4, 5, 6, 7].map((i) => css(`--th-ramp-${i}`));

function breaks(values) {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  return v.length ? [1, 2, 3, 4, 5, 6].map((i) => v[Math.floor((i / 7) * (v.length - 1))]) : null;
}
function rampColor(value, br, invert) {
  if (!Number.isFinite(value) || !br) return null;
  let i = br.findIndex((b) => value <= b);
  if (i < 0) i = 6;
  return RAMP()[invert ? 6 - i : i];
}
function fmt(o, v, meta) {
  if (!Number.isFinite(v)) return t("map.noData");
  const L2 = lang();
  switch (o.format) {
    case "money": return money(v, meta.currency, L2);   // text (tooltip/legend): SVG sign cannot be a string
    case "percent": return `${v > 0 ? "+" : ""}${num(v * 100, L2)}%`;
    case "distance": return formatValue("dist_park_m", v, { lang: L2 });
    case "signed": return `${v > 0 ? "+" : ""}${num(v, L2)}`;
    case "years": return `${num(v, L2)} ${t("unit.years")}`;
    case "dec1": return num(v, L2, 1);
    case "dec2": return num(v, L2, 2);
    default: return num(v, L2);
  }
}
const areaName = (p) => p.ntaname || (lang() === "ar" ? p.name_ar || p.name_en : p.name_en || p.name_ar) || "";

export function createLayers(m, legendEl) {
  return { m, legendEl, overlay: "none", choropleth: null, active: new Map() };
}

export async function setOverlay(ly, meta, id) {
  ly.overlay = id;
  if (ly.choropleth) { ly.m.map.removeLayer(ly.choropleth); ly.choropleth = null; }
  if (id === "none") { ly.legendEl.hidden = true; return; }
  const o = meta.overlays.find((x) => x.id === id), { gj } = await loadAreas(ly.m, meta, meta.choropleth);
  if (ly.overlay !== id) return;
  const values = gj.features.map((f) => +f.properties[o.key]).filter(Number.isFinite), br = breaks(values);
  const red = css("--th-neg"), border = css("--th-map-border");
  ly.choropleth = L.geoJSON(gj, { renderer: ly.m.canvas,
    style: (f) => {
      const fill = rampColor(+f.properties[o.key], br, o.invert);
      return fill ? { color: border, weight: 1, fillColor: fill, fillOpacity: 0.55 }
        : { color: red, weight: 1.5, dashArray: "4 4", opacity: 0.8, fillColor: red, fillOpacity: 0.08 };   // no data
    },
    onEachFeature: (f, lyr) => lyr.bindTooltip(h("div", {}, h("div", { class: "th-popup__title" }, h("bdi", {}, areaName(f.properties))),
      h("div", { class: "th-popup__meta" }, `${t(`overlays.${o.id}`)}: `, h("bdi", {}, fmt(o, +f.properties[o.key], meta)))),
      { sticky: true, direction: "top", className: "th-tooltip" }),
  }).addTo(ly.m.map);
  ly.m.marker?.setZIndexOffset(1000);
  legend(ly, o, values, meta);
}

function legend(ly, o, values, meta) {
  const lo = Math.min(...values), hi = Math.max(...values);
  ly.legendEl.hidden = false;
  replace(ly.legendEl, h("p", { class: "th-legend__title" }, t(`overlays.${o.id}`)), h("div", { class: "th-legend__bar" }),
    h("div", { class: "th-legend__labels" }, h("bdi", {}, fmt(o, o.invert ? hi : lo, meta)), h("bdi", {}, fmt(o, o.invert ? lo : hi, meta))),
    h("div", { class: "th-legend__nodata" }, h("span", { class: "th-legend__swatch" }), t("map.noData")));
}

function popup(title, ...lines) {
  return h("div", {}, h("div", { class: "th-popup__title" }, h("bdi", {}, title)), lines.map((l) => h("div", { class: "th-popup__meta" }, l)));
}

const ACTIVITY = {
  async heatmap(ly, meta, a) {
    const d = await request(a.url), pts = d.ntas || d.districts || [];
    const br = breaks(pts.map((p) => p.median_psf ?? p.median_psqm));
    return L.layerGroup(pts.map((p) => {
      const v = p.median_psf ?? p.median_psqm;
      return L.circleMarker([p.lat, p.lon], { renderer: ly.m.canvas, radius: 6 + 18 * Math.sqrt(p.activity_norm || 0), weight: 1,
        color: css("--th-marker-outline"), fillColor: rampColor(v, br) || css("--th-primary"), fillOpacity: 0.85 })
        .bindPopup(popup(p.name || p.district_ar, t("market.sales", { n: p.sale_count ?? p.deed_count, period: d.period }),
          h("span", {}, moneyNode(v, meta.currency, lang()), " / ", unitLabel(meta.area_unit, lang()))));
    }));
  },
  async listings(ly, meta, a) {
    const d = await request(a.url), F = a.fields, br = breaks(d.features.map((f) => f.properties[F.ppu]));
    return L.layerGroup(d.features.map((f) => {
      const p = f.properties, [lon, lat] = f.geometry.coordinates;
      const link = p.url && h("a", { href: p.url, target: "_blank", rel: "noopener" }, t("market.viewListing"));
      return L.circleMarker([lat, lon], { renderer: ly.m.canvas, radius: 4, weight: 1, color: css("--th-marker-outline"),
        fillColor: rampColor(p[F.ppu], br), fillOpacity: 0.9 })
        .bindPopup(popup(`${t(`types.${p[F.type]}`)} · ${p[F.place]}`, moneyNode(p[F.price], meta.currency, lang()),
          h("span", {}, num(p[F.area], lang()), " ", unitLabel(meta.area_unit, lang())), link));
    }));
  },
  async sales(ly, meta, a) {
    const group = L.layerGroup(), cache = new Map();
    const refresh = async () => {
      if (ly.m.map.getZoom() < 13) return group.clearLayers();
      const b = ly.m.map.getBounds(), { tile, min_lat: y0, min_lon: x0 } = a.grid, keys = [];
      for (let ty = Math.floor((b.getSouth() - y0) / tile); ty <= Math.floor((b.getNorth() - y0) / tile); ty++)
        for (let tx = Math.floor((b.getWest() - x0) / tile); tx <= Math.floor((b.getEast() - x0) / tile); tx++) keys.push([tx, ty]);
      const all = await Promise.all(keys.slice(0, 16).map(([tx, ty]) => {
        const k = `${tx}:${ty}`;
        if (!cache.has(k)) cache.set(k, request(`${a.url}?tx=${tx}&ty=${ty}`).then((d) => d.sales || []).catch(() => []));
        return cache.get(k);
      }));
      group.clearLayers();
      all.flat().forEach((s) => L.circleMarker([s.latitude, s.longitude], { renderer: ly.m.canvas, radius: 5, weight: 2,
        color: css("--th-marker-outline"), fillColor: css("--th-primary"), fillOpacity: 1 })
        .bindPopup(popup(s.address, moneyNode(s.sale_price, meta.currency, lang()), `${s.sale_date} · ${s.bldgclass}`)).addTo(group));
    };
    group.on("add", () => { ly.m.map.on("moveend", refresh); refresh(); });
    group.on("remove", () => ly.m.map.off("moveend", refresh));
    return group;
  },
};

export async function toggleActivity(ly, meta, id) {
  if (ly.active.has(id)) { ly.m.map.removeLayer(ly.active.get(id)); ly.active.delete(id); return; }
  const a = meta.activity.find((x) => x.id === id), layer = await ACTIVITY[a.kind](ly, meta, a);
  ly.active.set(id, layer.addTo(ly.m.map));
  ly.m.marker?.setZIndexOffset(1000);
}

export function clearLayers(ly) {
  if (ly.choropleth) ly.m.map.removeLayer(ly.choropleth);
  ly.active.forEach((l) => ly.m.map.removeLayer(l));
  Object.assign(ly, { choropleth: null, overlay: "none" });
  ly.active.clear();
  ly.legendEl.hidden = true;
}

/** Layers menu (radio for overlays, checkbox for activity). */
export function layersMenu(ly, meta, onChange) {
  const opt = (id, label, ic, on, role) => h("button", { type: "button", class: "th-layer-opt", role, "aria-checked": String(on),
    onclick: () => onChange(id) }, icon(ic, { size: 16 }), h("span", {}, label));
  const group = (g) => meta.overlays.filter((o) => o.group === g).map((o) => opt(o.id, t(`overlays.${o.id}`), "map-pin", ly.overlay === o.id, "menuitemradio"));
  return [opt("none", t("map.layerNone"), "x", ly.overlay === "none", "menuitemradio"),
    h("p", { class: "th-layers__title" }, t("map.groups.price")), group("price"),
    h("p", { class: "th-layers__title" }, t("map.groups.activity")),
    meta.activity.map((a) => opt(`act:${a.id}`, t(`activity.${a.id}`), a.kind === "heatmap" ? "flame" : "map-pin", ly.active.has(a.id), "menuitemcheckbox")),
    h("p", { class: "th-layers__title" }, t("map.groups.area")), group("area")];
}
