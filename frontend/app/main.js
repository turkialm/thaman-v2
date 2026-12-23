// Valuation page entry (spec v2 Phase 5). One implementation for every city.
import { replace, $ } from "../shared/ui/dom.js";
import { icon } from "../shared/ui/icons.js";
import { load, t, apply, current as lang } from "../shared/ui/i18n.js";
import { useSvgSign } from "../shared/ui/format.js";
import { emptyState, toast, bottomSheet, skeleton } from "../shared/ui/feedback.js";
import { search, bindSlashShortcut } from "../shared/ui/search.js";
import { topbar, initTheme, setTheme } from "../shared/ui/topbar.js";
import { CITIES, DEFAULT_CITY, cityIds, getCity } from "../shared/cities.js";
import { getMeta, predict, geocode, latest } from "./api.js";
import * as M from "./map.js";
import * as LY from "./layers.js";
import { renderForm, renderLocation } from "./form.js";
import { renderResults, showLoading, showError, scrollToResult, fillExplanation } from "./results.js";
import { share, addToCompare } from "./report.js";

const S = { city: null, meta: null, loc: null, type: null, values: {}, last: null, input: null, form: null };
const predictCh = latest();
const mobile = () => matchMedia("(max-width: 639px)").matches;
let m, ly, sheet;

/* ── URL state (shareable): ?city&lang&lat&lon&type&<field>=…&autorun=1 ── */
function url(autorun = !!S.last) {
  const q = new URLSearchParams({ city: S.city.id, lang: lang() });
  if (S.loc) { q.set("lat", S.loc.lat.toFixed(6)); q.set("lon", S.loc.lon.toFixed(6)); }
  if (S.type) q.set("type", S.type);
  Object.entries(S.values).forEach(([k, v]) => v !== "" && v != null && q.set(k, v));
  if (autorun) q.set("autorun", "1");
  return `${location.origin}${location.pathname}?${q}`;
}
const syncUrl = () => history.replaceState(null, "", url());

/* ── Top bar, search, controls ─────────────────────────────────────── */
function renderChrome() {
  replace($("#topbarSlot"), topbar({
    cities: cityIds.map((id) => ({ id, switchLabel: CITIES[id].switch })), city: S.city?.id,
    onCity: (id) => setCity(id), onLang: (l) => setLang(l), onTheme: toggleTheme,
    links: [{ href: "/ui/charts.html", icon: "bar-chart-3", key: "nav.analytics" }, { href: "/ui/batch.html", icon: "layers-2", key: "nav.batch" },
      { href: "/ui/method.html", icon: "file-text", key: "nav.method" },
      { href: "/docs", icon: "external-link", key: "nav.api", external: true }],
  }));
  for (const [id, ic, key] of [["zoomIn", "plus", "map.zoomIn"], ["zoomOut", "minus", "map.zoomOut"], ["locate", "locate-fixed", "map.locate"], ["layersBtn", "layers", "map.layers"]]) {
    replace($(`#${id}`), icon(ic)); $(`#${id}`).setAttribute("aria-label", t(key));
  }
  renderSearch();
  apply();
}
function renderSearch() {
  if (!S.meta) return;
  const mk = () => search({ fetchResults: (q) => geocode(S.meta, q, lang()), onPick: (r) => setLocation(r.lat, r.lon, { zoom: 16 }) });
  replace($("#mapSearchSlot"), mk()); replace($("#panelSearchSlot"), mk());
}
function toggleTheme() {
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  renderChrome();
  if (S.meta) M.drawMask(m, S.meta);
  if (ly.overlay !== "none") LY.setOverlay(ly, S.meta, ly.overlay);
}

/* ── Location ──────────────────────────────────────────────────────── */
const areaName = (p) => p && (p.ntaname || (lang() === "ar" ? p.name_ar || p.name_en : p.name_en || p.name_ar));
async function setLocation(lat, lon, { fly = true, zoom = 15, drag = false, known = null } = {}) {
  const onDrag = (a, b) => setLocation(a, b, { fly: false, drag: true });
  // Pin first: the coverage check can wait for the area polygons on a slow first load (~0.5 s live; ledger L-21)
  M.placeMarker(m, lat, lon, onDrag, t("form.location"));
  // Example points are inside coverage by construction (/meta; the API still answers 422 outside), so they skip the
  // polygon download: before it a first click waited 1.5-4.8 s live, after it 0.2 s (2026-12-19)
  const cov = known ? { ok: true, props: null, ...known } : await M.covers(m, S.meta, lat, lon);
  if (!cov.ok) {   // trap 7: never call the API for out-of-coverage points
    toast(t("error.outside", { city: S.city.name[lang()] || S.city.name.en }), { kind: "warning" });
    if (S.loc) M.placeMarker(m, S.loc.lat, S.loc.lon); else M.removeMarker(m);
    return false;
  }
  predictCh.abort();   // trap 6: location changed
  S.loc = { lat, lon, region: cov.region, label: cov.label || areaName(cov.props) || `${lat.toFixed(5)}, ${lon.toFixed(5)}`, sub: S.city.name[lang()] || S.city.name.en };
  M.placeMarker(m, lat, lon, onDrag, t("form.location"));
  if (fly) M.flyTo(m, [lat, lon], Math.max(m.map.getZoom(), zoom));
  replace($("#intro"));
  renderFormNow();
  if (mobile()) sheet.set("half");
  return true;
}

/* ── Form + estimate ───────────────────────────────────────────────── */
function renderFormNow() {
  S.form = renderForm($("#form"), S.meta, S, lang(), estimate);
  renderLocation($("#form"), S.loc, lang());
}
async function estimate() {
  const values = S.form?.read();
  if (!values || !S.loc) return;
  S.values = values;
  const input = { lat: S.loc.lat, lon: S.loc.lon, region: S.loc.region, type: S.type, values };
  const btn = $("#submit");
  btn?.setBusy?.(true);
  showLoading($("#results"));
  if (mobile()) sheet.set("full");
  try {
    const r = await predictCh.run((signal) => predict(S.city, input, signal, { explain: false }));
    Object.assign(S, { last: r, input });
    showResults();
    syncUrl();
    scrollToResult($("#results"));
    if (r.explained === false) {   // NYC: the explanation is still being computed on the server
      btn?.setBusy?.(false);
      try {
        const full = await predictCh.run((signal) => predict(S.city, input, signal));
        S.last = full;
        fillExplanation($("#results"), full, S.meta);
      } catch (err) {   // keep the price on screen; only the explanation is lost
        if (err.name !== "AbortError") $("#results .th-shap-pending")?.remove();
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") showError($("#results"), err, estimate);
  } finally { btn?.setBusy?.(false); }
}
function showResults() {
  renderResults($("#results"), S.last, S.meta, S.input, {
    onShare: () => share(url(true)),
    onCompare: () => addToCompare({ place: S.loc.label, type: S.type, area: S.last.area, unit: S.meta.area_unit,
      ppu: S.last.price_per_unit, prediction: S.last.prediction, currency: S.last.currency }),
    onNearby: (row, r) => ringNearby(row, r),
  });
}
function ringNearby(row) {
  const v = S.last.nearby.find((n) => n.feature === row.feature)?.value;
  const mm = row.feature.match(/(\d+)(m|km)$/), radius = /_m$/.test(row.feature) ? v : mm && +mm[1] * (mm[2] === "km" ? 1000 : 1);
  if (!radius || !S.loc) return;
  m.ring && m.map.removeLayer(m.ring);
  const col = getComputedStyle(document.documentElement).getPropertyValue("--th-primary").trim();
  m.ring = window.L.circle([S.loc.lat, S.loc.lon], { radius, color: col, weight: 2, dashArray: "6 6", fillOpacity: 0.06 }).addTo(m.map);
  m.map.fitBounds(m.ring.getBounds(), { padding: [40, 40] });
}

/* ── City + language ───────────────────────────────────────────────── */
async function setCity(id, { initial = false } = {}) {
  predictCh.abort();   // trap 6
  S.city = getCity(id);
  Object.assign(S, { loc: null, type: null, values: {}, last: null, input: null });
  replace($("#form"), ...skeleton("form").childNodes); replace($("#results")); replace($("#intro"), emptyState(3));
  M.removeMarker(m); LY.clearLayers(ly);
  M.showCity(m, S.city, { initial });
  S.meta = await getMeta(S.city);
  if (S.meta.currency_svg_sign) useSvgSign(S.meta.currency);
  M.drawMask(m, S.meta);
  M.loadAreas(m, S.meta, S.meta.choropleth);
  try { localStorage.setItem("th-city", S.city.id); } catch (_) {}
  document.title = `THAMAN · ${S.city.name[lang()] || S.city.name.en}`;
  renderChrome(); renderIntro(); renderFormNow(); renderLayersMenu();
  if (!initial) syncUrl();
}
function renderIntro() {
  replace($("#intro"), emptyState(S.meta.examples.map((e) => ({ label: t(`examples.${e.id}`), onClick: async () => {
    Object.assign(S, { type: e.type, values: { ...e.values } });
    showLoading($("#results"));   // feedback now, before the coverage check (ledger L-21)
    if (await setLocation(e.lat, e.lon, { known: { region: e.region ?? null, label: t(`examples.${e.id}`) } })) estimate(); else replace($("#results"));
  } }))));
}
async function setLang(l) {
  const busy = $("#submit")?.hasAttribute("aria-busy");
  predictCh.abort();   // trap 6
  S.values = S.form ? Object.fromEntries([...S.meta.fields, ...S.meta.more_fields].map((f) => [f.id, $(`#f-${f.id}`)?.value ?? ""])) : S.values;
  await load(l);
  try { localStorage.setItem("th-lang", l); } catch (_) {}
  renderChrome(); renderFormNow(); renderLayersMenu();
  S.loc ? replace($("#intro")) : renderIntro();
  if (busy) estimate(); else if (S.last) showResults();
  if (ly.overlay !== "none") LY.setOverlay(ly, S.meta, ly.overlay);
  m.map.invalidateSize(); syncUrl();
}

/* ── Layers menu + map controls ────────────────────────────────────── */
function renderLayersMenu() {
  replace($("#layersMenu"), ...LY.layersMenu(ly, S.meta, async (id) => {
    if (id.startsWith("act:")) await LY.toggleActivity(ly, S.meta, id.slice(4)); else await LY.setOverlay(ly, S.meta, id);
    renderLayersMenu();
  }).flat());
}
function bindControls() {
  $("#zoomIn").onclick = () => m.map.zoomIn();
  $("#zoomOut").onclick = () => m.map.zoomOut();
  $("#locate").onclick = () => navigator.geolocation?.getCurrentPosition((p) => setLocation(p.coords.latitude, p.coords.longitude, { zoom: 16 }),
    () => toast(t("map.locateFail"), { kind: "warning" }), { timeout: 8000 });
  const btn = $("#layersBtn"), menu = $("#layersMenu");
  btn.onclick = () => { menu.hidden = !menu.hidden; btn.setAttribute("aria-expanded", String(!menu.hidden)); };
  document.addEventListener("click", (e) => { if (!menu.hidden && !e.target.closest("#layersMenu, #layersBtn")) { menu.hidden = true; btn.setAttribute("aria-expanded", "false"); } });
  menu.addEventListener("keydown", (e) => { if (e.key === "Escape") { menu.hidden = true; btn.focus(); } });
}

/* ── Boot ──────────────────────────────────────────────────────────── */
async function applyUrl(q) {
  const type = q.get("type") || S.city.legacyTypes?.[q.get("rtype")] || q.get("bldg")?.toUpperCase();
  if (type && S.meta.property_types.some((p) => p.id === type)) S.type = type;
  for (const f of [...S.meta.fields, ...S.meta.more_fields]) {
    const v = q.get(f.id) ?? (f.id === "area" ? q.get("sqft") : null);
    if (v) S.values[f.id] = v;
  }
  const lat = parseFloat(q.get("lat")), lon = parseFloat(q.get("lon") ?? q.get("lng"));
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return renderFormNow();
  await M.loadAreas(m, S.meta, S.meta.choropleth).catch(() => {});
  if (await setLocation(lat, lon, { fly: false })) {
    m.map.setView([lat, lon], 15, { animate: false });
    if (q.get("autorun") === "1") estimate();
  }
}

const q = new URLSearchParams(location.search);
let saved = {};
try { saved = { lang: localStorage.getItem("th-lang"), city: localStorage.getItem("th-city") }; } catch (_) {}
initTheme();
if (q.get("theme")) setTheme(q.get("theme") === "dark" ? "dark" : "light", false);
await load(q.get("lang") || saved.lang || "en");
m = M.createMap($("#map"), (lat, lon) => setLocation(lat, lon, { fly: false }));
ly = LY.createLayers(m, $("#legend"));
sheet = bottomSheet($("#panel"), $("#sheetHandle"));
bindControls(); bindSlashShortcut();
await setCity(CITIES[q.get("city")] ? q.get("city") : CITIES[saved.city] ? saved.city : DEFAULT_CITY, { initial: true });
await applyUrl(q);
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/ui/sw.js").catch(() => {});
