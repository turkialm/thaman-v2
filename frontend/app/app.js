/* THAMAN valuation page — one implementation for every city (spec §1, §6).
   City-specific data comes only from THCities; strings only from THI18n. */
(function () {
  "use strict";

  const { icon } = THIcons;
  const UI = THUI;
  const t = (k, v) => THI18n.t(k, v);
  const esc = UI.esc;
  const $ = (sel, root = document) => root.querySelector(sel);
  const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const isMobile = () => matchMedia("(max-width: 639px)").matches;
  const L10N = (obj) => (obj ? obj[THI18n.lang] || obj.en : "");

  /* ── State ─────────────────────────────────────────────────────────── */
  const state = {
    city: null,          // config object
    loc: null,           // { lat, lon, region, label, sub }
    type: null,          // property type id
    values: {},          // field id → value
    last: null,          // normalized prediction
    lastInput: null,
    overlay: "none",
    activity: new Set(),
    compare: loadCompare(),
    busy: null,          // AbortController
  };
  const geo = {};        // city id → { geojson, index: [{ bbox, feature }] }

  /* ── Map ───────────────────────────────────────────────────────────── */
  const map = L.map("map", { zoomControl: false, attributionControl: true, preferCanvas: true });
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
    maxZoom: 19,
  }).addTo(map);
  const canvas = L.canvas({ padding: 0.3 });
  const layers = { choropleth: null, heatmap: null, sales: null, listings: null, highlight: null, mask: null };
  // Out-of-coverage mask sits under every data layer and never takes clicks
  map.createPane("coverage");
  map.getPane("coverage").style.zIndex = 350;
  map.getPane("coverage").style.pointerEvents = "none";
  let marker = null;

  const pinIcon = () => L.divIcon({
    className: "th-pin-marker",
    html: THBrand.mark({ size: 36, outline: true, title: t("form.location") }),
    iconSize: [36, 36], iconAnchor: [18, 34], popupAnchor: [0, -30],
  });

  function placeMarker(lat, lon) {
    if (!marker) {
      marker = L.marker([lat, lon], { icon: pinIcon(), draggable: true, keyboard: true, autoPan: true }).addTo(map);
      marker.on("dragend", (e) => {
        const p = e.target.getLatLng();
        setLocation(p.lat, p.lng, { fly: false, fromDrag: true });
      });
    } else marker.setLatLng([lat, lon]);
  }
  function removeMarker() { if (marker) { map.removeLayer(marker); marker = null; } }

  function flyTo(latlng, zoom) {
    if (reducedMotion()) map.setView(latlng, zoom, { animate: false });
    else map.flyTo(latlng, zoom, { duration: 0.9 });
  }

  /* ── Geometry helpers (coverage + region lookup) ───────────────────── */
  function ringContains(ring, lon, lat) {
    let inside = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
      const [xi, yi] = ring[i], [xj, yj] = ring[j];
      if ((yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }
  function polyContains(coords, lon, lat) {
    if (!ringContains(coords[0], lon, lat)) return false;
    for (let h = 1; h < coords.length; h++) if (ringContains(coords[h], lon, lat)) return false;
    return true;
  }
  function featureContains(f, lon, lat) {
    const gm = f.geometry;
    if (!gm) return false;
    if (gm.type === "Polygon") return polyContains(gm.coordinates, lon, lat);
    if (gm.type === "MultiPolygon") return gm.coordinates.some((c) => polyContains(c, lon, lat));
    return false;
  }
  function bboxOf(f) {
    let s = 90, w = 180, n = -90, e = -180;
    const walk = (c) => { if (typeof c[0] === "number") { w = Math.min(w, c[0]); e = Math.max(e, c[0]); s = Math.min(s, c[1]); n = Math.max(n, c[1]); } else c.forEach(walk); };
    walk(f.geometry.coordinates);
    return [s, w, n, e];
  }
  async function loadGeo(city) {
    if (geo[city.id]) return geo[city.id];
    const gj = await THApi.request(city.api.layers.choropleth);
    const index = gj.features.filter((f) => f.geometry && f.geometry.type !== "Point")
      .map((f) => ({ bbox: bboxOf(f), feature: f }));
    geo[city.id] = { geojson: gj, index };
    return geo[city.id];
  }
  function findArea(city, lat, lon) {
    const g = geo[city.id];
    if (!g) return null;
    for (const { bbox: [s, w, n, e], feature } of g.index) {
      if (lat < s || lat > n || lon < w || lon > e) continue;
      if (featureContains(feature, lon, lat)) return feature.properties;
    }
    return null;
  }
  function areaName(props) {
    if (!props) return "";
    const ar = THI18n.lang === "ar";
    return props.ntaname || (ar ? props.name_ar || props.name_en : props.name_en || props.name_ar) || "";
  }

  /* ── Location ──────────────────────────────────────────────────────── */
  function covers(city, lat, lon) {
    if (!THCities.inBBox(city, lat, lon)) return { ok: false };
    if (city.coverage.polygons) {
      if (!geo[city.id]) return { ok: true, pending: true };   // polygons still loading
      const props = findArea(city, lat, lon);
      if (!props) return { ok: false };
      return { ok: true, region: props[city.coverage.regionProp] != null ? +props[city.coverage.regionProp] : null, props };
    }
    return { ok: true, props: findArea(city, lat, lon) };
  }

  function setLocation(lat, lon, { fly = true, zoom = 15, fromDrag = false } = {}) {
    const city = state.city;
    const cov = covers(city, lat, lon);
    if (!cov.ok) {
      UI.toast(t("error.outside", { city: L10N(city.name) }), { kind: "warning" });
      if (fromDrag && state.loc) placeMarker(state.loc.lat, state.loc.lon);
      return false;
    }
    const props = cov.props || null;
    const region = cov.region ?? null;
    const regionName = city.regions && region ? L10N(city.regions[region]) : "";
    const label = areaName(props) || `${lat.toFixed(5)}, ${lon.toFixed(5)}`;
    state.loc = { lat, lon, region, label, sub: regionName || L10N(city.name) };
    placeMarker(lat, lon);
    if (fly) flyTo([lat, lon], Math.max(map.getZoom(), zoom));
    renderLocationLine();
    updateSubmit();
    $("#intro").innerHTML = "";
    if (isMobile()) sheet.set("half");
    return true;
  }

  /* ── Top bar ───────────────────────────────────────────────────────── */
  let citySeg;
  function renderChrome() {
    $("#brand").innerHTML = THBrand.logo({ variant: "full", mono: true, size: 28 }) + THBrand.logo({ variant: "compact", mono: true, size: 24 });
    document.querySelectorAll("[data-icon]").forEach((el) => { el.innerHTML = icon(el.dataset.icon, { size: 16 }); });
    const sw = $("#citySwitch");
    if (!sw.querySelector("button")) {
      THCities.ids.forEach((id) => {
        const b = document.createElement("button");
        b.type = "button";
        b.dataset.value = id;
        b.textContent = THCities.get(id).switchLabel;
        sw.appendChild(b);
      });
      citySeg = UI.segmented(sw, { onChange: (id) => setCity(id) });
    }
    document.querySelectorAll(".th-lang button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === THI18n.lang)));
    const dark = document.documentElement.dataset.theme === "dark";
    const tb = $("#themeToggle");
    tb.innerHTML = icon(dark ? "sun" : "moon");
    tb.setAttribute("aria-label", t(dark ? "theme.toLight" : "theme.toDark"));
    tb.title = tb.getAttribute("aria-label");
    $("#zoomIn").innerHTML = icon("plus"); $("#zoomIn").setAttribute("aria-label", t("map.zoomIn"));
    $("#zoomOut").innerHTML = icon("minus"); $("#zoomOut").setAttribute("aria-label", t("map.zoomOut"));
    $("#locate").innerHTML = icon("locate-fixed"); $("#locate").setAttribute("aria-label", t("map.locate"));
    $("#layersBtn").innerHTML = icon("layers"); $("#layersBtn").setAttribute("aria-label", t("map.layers"));
    THI18n.apply(document);
  }

  /* ── Search (floating on map / inside panel on mobile) ─────────────── */
  function searchMarkup(id) {
    return `<div class="th-search" id="${id}">
      <div class="th-search__box">${icon("search")}
        <input class="th-search__input" type="search" autocomplete="off" spellcheck="false"
               placeholder="${esc(t("search.placeholder"))}" aria-label="${esc(t("search.label"))}" aria-controls="${id}-list" />
        <button type="button" class="th-btn th-btn--ghost th-btn--icon th-btn--sm th-search__clear" aria-label="${esc(t("search.clear"))}">${icon("x", { size: 16 })}</button>
        <kbd class="th-search__kbd" title="${esc(t("search.hint"))}">/</kbd>
      </div>
      <ul class="th-search__results" id="${id}-list"></ul></div>`;
  }
  function renderSearch() {
    [["#mapSearchSlot", "mapSearch"], ["#panelSearchSlot", "panelSearch"]].forEach(([slot, id]) => {
      $(slot).innerHTML = searchMarkup(id);
      UI.search($("#" + id), {
        fetchResults: (q) => THApi.geocode(state.city, q, THI18n.lang),
        onPick: (r) => setLocation(r.lat, r.lon, { zoom: 16 }),
      });
    });
  }

  /* ── Intro / empty state ───────────────────────────────────────────── */
  function renderIntro() {
    if (state.loc) { $("#intro").innerHTML = ""; return; }
    const ex = state.city.exampleAddresses;
    $("#intro").innerHTML = UI.emptyState(ex.map((e) => ({ label: L10N(e.label) })));
    $("#intro").querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
      const e = ex[+b.dataset.example];
      state.type = e.type;
      state.values.area = e.area;
      if (e.age != null) state.values.age = e.age;
      renderForm();
      if (setLocation(e.lat, e.lon, { zoom: 15 })) estimate();
    }));
  }

  /* ── Form ──────────────────────────────────────────────────────────── */
  function unitFor(f) {
    if (f.unitKey === "area") return L10N(state.city.areaUnitLabel);
    if (f.unitKey === "years") return t("unit.years");
    if (f.unitKey === "currency") return state.city.currency;
    return "";
  }
  function fieldLabel(f) { return f.label ? L10N(f.label) : t(`form.${f.id}`); }

  function fieldHtml(f) {
    const id = `f-${f.id}`;
    const v = state.values[f.id] ?? f.value ?? "";
    const help = f.help ? `<span class="th-field__help" id="${id}-help">${esc(L10N(f.help))}</span>` :
      (!f.required && f.kind !== "bldgclass" ? `<span class="th-field__help">${esc(t("form.optional"))}</span>` : "");
    const err = `<span class="th-field__error" id="${id}-err">${icon("circle-alert", { size: 16 })}<span></span></span>`;
    let control = "";
    if (f.kind === "number") {
      const unit = unitFor(f);
      control = `<div class="th-input-wrap"><input class="th-input th-num${unit ? " th-input--with-suffix" : ""}" id="${id}" type="number"
        inputmode="${f.int ? "numeric" : "decimal"}" min="${f.min}" max="${f.max}" ${f.int ? 'step="1"' : 'step="any"'}
        value="${esc(v)}" placeholder="${esc(f.placeholder ?? "")}" ${f.required ? "required" : ""} aria-describedby="${id}-err" />
        ${unit ? `<span class="th-input__suffix">${esc(unit)}</span>` : ""}</div>`;
    } else if (f.kind === "stepper") {
      control = `<div class="th-stepper" data-stepper="${f.id}">
        <button type="button" data-step="-1" aria-label="−">${icon("minus")}</button>
        <input class="th-num" id="${id}" type="number" inputmode="numeric" min="${f.min}" max="${f.max}" step="1" value="${esc(v)}" aria-describedby="${id}-err" />
        <button type="button" data-step="1" aria-label="+">${icon("plus")}</button></div>`;
    } else if (f.kind === "select") {
      control = `<div class="th-select-wrap"><select class="th-select" id="${id}">${f.options.map((o) =>
        `<option value="${esc(o.v)}" ${String(v) === String(o.v) ? "selected" : ""}>${esc(L10N(o))}</option>`).join("")}</select>${icon("chevron-down")}</div>`;
    } else if (f.kind === "bldgclass") {
      control = `<div class="th-combo"><input class="th-input th-num" id="${id}" type="text" maxlength="2" autocomplete="off"
        value="${esc(v)}" placeholder="A1" role="combobox" aria-expanded="false" aria-controls="${id}-list" aria-describedby="${id}-help" />
        <ul class="th-combo__list" id="${id}-list" role="listbox" hidden></ul></div>`;
      return `<div class="th-field th-field--wide" data-field="${f.id}"><label class="th-field__label" for="${id}">${esc(t("form.bldgclass"))}</label>${control}
        <span class="th-field__help" id="${id}-help">${esc(t("form.bldgclassHelp"))}</span></div>`;
    }
    return `<div class="th-field" data-field="${f.id}"><label class="th-field__label" for="${id}">${esc(fieldLabel(f))}</label>${control}${help}${err}</div>`;
  }

  function renderForm() {
    const city = state.city;
    if (!state.type) state.type = city.propertyTypes[0].id;
    const types = city.propertyTypes.map((p) => `
      <button type="button" class="th-chip" data-type="${p.id}" aria-pressed="${p.id === state.type}">${icon(p.icon, { size: 16 })}<span>${esc(L10N(p.label))}</span></button>`).join("");
    $("#form").innerHTML = `
      <h2 class="th-form-title" id="formTitle">${esc(t("form.title"))}</h2>
      <div class="th-field"><span class="th-field__label">${esc(t("form.location"))}</span><div class="th-location" id="locLine"></div></div>
      <fieldset class="th-field" style="border:0;padding:0;margin:0">
        <legend class="th-field__label" style="margin-block-end:6px">${esc(t("form.type"))}</legend>
        <div class="th-chips" id="types">${types}</div></fieldset>
      <div class="th-form-grid">${city.fields.map(fieldHtml).join("")}</div>
      ${city.moreFields.length ? `<details class="th-disclosure"><summary>${icon("chevron-down", { size: 16 })}<span>${esc(t("form.more"))}</span></summary>
        <div class="th-disclosure__body th-form-grid">${city.moreFields.map(fieldHtml).join("")}</div></details>` : ""}
      <button type="submit" class="th-btn th-btn--accent th-btn--lg th-btn--block" id="submit">${icon("sparkles")}<span id="submitText"></span></button>`;
    renderLocationLine();
    updateSubmit();
    bindForm();
  }

  function renderLocationLine() {
    const el = $("#locLine");
    if (!el) return;
    const l = state.loc;
    if (l) el.setAttribute("data-set", ""); else el.removeAttribute("data-set");
    el.innerHTML = `${icon("map-pin")}<span class="th-location__text">${l
      ? `<bdi>${esc(l.label)}</bdi><span class="th-location__sub"><bdi>${esc(l.sub)}</bdi> · <bdi class="th-num">${l.lat.toFixed(5)}, ${l.lon.toFixed(5)}</bdi></span>`
      : esc(t("form.locationNone"))}</span>`;
  }
  function updateSubmit() {
    const b = $("#submit");
    if (!b) return;
    b.disabled = !state.loc;
    $("#submitText").textContent = state.loc ? t("form.submit") : t("form.pickFirst");
  }

  function bindForm() {
    const form = $("#form");
    form.querySelectorAll("[data-type]").forEach((b) => b.addEventListener("click", () => {
      state.type = b.dataset.type;
      form.querySelectorAll("[data-type]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      const def = state.city.propertyTypes.find((p) => p.id === state.type)?.defaults;
      if (def) {   // sensible defaults for the steppers when the type changes
        if (def.floors != null && $("#f-floors")) $("#f-floors").value = def.floors;
        if (def.units != null && $("#f-units")) $("#f-units").value = def.units;
      }
    }));
    form.querySelectorAll("[data-stepper]").forEach((s) => {
      const input = s.querySelector("input");
      s.querySelectorAll("[data-step]").forEach((b) => b.addEventListener("click", () => {
        const v = (+input.value || 0) + +b.dataset.step;
        input.value = Math.max(+input.min, Math.min(+input.max, v));
        input.dispatchEvent(new Event("input"));
      }));
    });
    form.querySelectorAll("input, select").forEach((el) => el.addEventListener("input", () => {
      el.closest(".th-field")?.removeAttribute("data-invalid");
    }));
    const bc = $("#f-bldgclass");
    if (bc) bindBldgClass(bc);
    form.addEventListener("submit", (e) => { e.preventDefault(); estimate(); });
  }

  /* NYC building-class combobox (codes from /bldgclasses) */
  let bldgCodes = null;
  async function bindBldgClass(input) {
    const list = $("#" + input.id + "-list");
    if (!bldgCodes && state.city.api.bldgclasses) {
      try { bldgCodes = (await THApi.request(state.city.api.bldgclasses)).bldgclasses || []; } catch (_) { bldgCodes = []; }
    }
    let active = -1;
    const show = () => {
      const q = input.value.trim().toUpperCase();
      const hits = (bldgCodes || []).filter((c) => c.startsWith(q)).slice(0, 12);
      list.innerHTML = q ? hits.map((c, i) => `<li class="th-combo__opt" role="option" aria-selected="${i === active}" data-code="${c}"><span class="th-combo__code">${c}</span></li>`).join("") : "";
      list.hidden = !list.innerHTML;
      input.setAttribute("aria-expanded", String(!list.hidden));
    };
    input.addEventListener("input", () => { active = -1; show(); });
    input.addEventListener("keydown", (e) => {
      const opts = list.querySelectorAll("[data-code]");
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); active = (active + (e.key === "ArrowDown" ? 1 : -1) + opts.length) % Math.max(opts.length, 1); show(); }
      if (e.key === "Enter" && active >= 0 && opts[active]) { e.preventDefault(); input.value = opts[active].dataset.code; list.hidden = true; }
      if (e.key === "Escape") list.hidden = true;
    });
    list.addEventListener("mousedown", (e) => { const o = e.target.closest("[data-code]"); if (o) { e.preventDefault(); input.value = o.dataset.code; list.hidden = true; } });
    input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; }, 120));
  }

  function readForm() {
    const city = state.city;
    const values = {};
    let ok = true;
    for (const f of [...city.fields, ...city.moreFields]) {
      const el = $("#f-" + f.id);
      if (!el) continue;
      const raw = el.value.trim();
      values[f.id] = raw;
      const field = el.closest(".th-field");
      if (f.kind === "bldgclass" || f.kind === "select") continue;
      const n = raw === "" ? null : +raw;
      let msg = "";
      if (n == null) { if (f.required) msg = t("form.required"); }
      else if (!isFinite(n) || n < f.min || n > f.max || (f.int && !Number.isInteger(n))) {
        msg = f.unitKey === "area" ? t("form.areaRange", { min: UI.number(f.min), max: UI.number(f.max), unit: unitFor(f) })
          : f.id === "age" ? t("form.ageRange", { max: f.max })
          : f.id === "year" ? t("form.yearRange", { min: f.min, max: f.max })
          : t("form.intRange", { min: f.min, max: f.max });
      }
      if (msg) {
        ok = false;
        field.setAttribute("data-invalid", "");
        $("#f-" + f.id + "-err span").textContent = msg;
        el.setAttribute("aria-invalid", "true");
      } else { field.removeAttribute("data-invalid"); el.removeAttribute("aria-invalid"); }
    }
    if (!ok) $("#form [data-invalid] input")?.focus();
    return ok ? values : null;
  }

  /* ── Estimate ──────────────────────────────────────────────────────── */
  async function estimate() {
    if (!state.loc) return;
    const values = readForm();
    if (!values) return;
    state.values = values;
    const city = state.city;
    const input = { lat: state.loc.lat, lon: state.loc.lon, region: state.loc.region, type: state.type, values };
    if (city.coverage.polygons && input.region == null) {   // polygons were still loading at click time
      await loadGeo(city);
      const cov = covers(city, input.lat, input.lon);
      if (!cov.ok) { UI.toast(t("error.outside", { city: L10N(city.name) }), { kind: "warning" }); return; }
      input.region = state.loc.region = cov.region;
    }
    if (state.busy) state.busy.abort();
    state.busy = new AbortController();
    const btn = $("#submit");
    btn.setAttribute("aria-busy", "true");
    $("#results").innerHTML = UI.resultSkeleton();
    if (isMobile()) sheet.set("full");
    try {
      const r = await THApi.predict(city, input, { signal: state.busy.signal });
      state.last = r;
      state.lastInput = input;
      renderResults();
      syncUrl(true);
      loadMarket(input);
      $("#results .th-result")?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
    } catch (err) {
      if (err.name === "AbortError") return;
      console.error(err);
      $("#results").innerHTML = UI.errorBanner(err.status ? t("error.predict") : t("error.network"));
      $("#results [data-action=retry]").addEventListener("click", estimate);
    } finally {
      btn.removeAttribute("aria-busy");
    }
  }

  /* ── Results ───────────────────────────────────────────────────────── */
  function describeFeature(feature, value, apiDesc) {
    const lang = THI18n.lang;
    const d = THFeatures.describe(feature, lang, apiDesc);
    // 0 for a measured quantity means "not available" in the feature row — don't print it
    const missing = value === 0 && ["currency", "dec1", "dec2", "index", "years"].includes(d.format);
    const valueText = missing ? "" : THFeatures.formatValue(feature, value, {
      lang, areaUnitLabel: L10N(state.city.areaUnitLabel), currency: state.city.currency,
    });
    return {
      label: d.label, icon: d.icon, valueText,
      sentence: (c) => t("shap.sentence", { label: valueText ? `${d.label} (${valueText})` : d.label, value: c }),
    };
  }

  function renderResults({ animate = true } = {}) {
    const r = state.last;
    if (!r) { $("#results").innerHTML = ""; return; }
    r.currency_label = L10N(state.city.currencyLabel);
    r.area_unit_label = L10N(state.city.areaUnitLabel);
    r.note = t("result.note", { model: state.city.model.name, medape: UI.number(r.medape, 2) });
    const descMap = Object.fromEntries(r.shap.map((s) => [s.feature, s.description]));
    let html = UI.resultCard(r);
    if (r.shap.length && r.base_value != null) {
      html += UI.shapChart({
        items: r.shap, base: r.base_value, prediction: r.prediction, currency: r.currency,
        describe: (f, v) => describeFeature(f, v, descMap[f]),
      });
    }
    html += priceCheckCard(r);
    html += nearbyCard(r);
    html += `<div id="market"></div>`;
    $("#results").innerHTML = html;
    if (animate) UI.animateResult($("#results"), r);
    UI.animateShap($("#results"));
    bindResultActions();
    $("#results").querySelectorAll("[data-feature]").forEach((b) => b.addEventListener("click", () => highlightFeature(b.dataset.feature)));
  }

  function priceCheckCard(r) {
    if (!r.asking && !r.qc) return "";
    const ar = THI18n.lang === "ar";
    const tiles = r.asking ? `
      <div class="th-pricecheck">
        <div class="th-metric"><span class="th-metric__label">${esc(t("market.asking", { source: r.asking.source }))}</span>
          <span class="th-metric__value"><bdi>${esc(UI.money(r.asking.total, r.currency))}</bdi></span></div>
        <div class="th-metric"><span class="th-metric__label">${esc(t("market.gap"))}</span>
          <span class="th-metric__value"><bdi>${r.asking.spread > 0 ? "+" : ""}${esc(UI.number(r.asking.spread, 1))}%</bdi></span></div>
      </div>` : "";
    const qc = r.qc ? `<div class="th-qc">
        <span class="th-conf th-conf--${r.qc.confidence_score >= 80 ? "high" : r.qc.confidence_score >= 70 ? "medium" : "low"}">${esc(t("market.reliability", { score: r.qc.confidence_score }))}</span>
        <span class="th-conf th-conf--${r.qc.sparse_market ? "low" : "high"}">${esc(t("market.comps", { n: r.qc.comparables_found }))}</span>
      </div>` : "";
    return `<section class="th-card"><h2 class="th-card__title">${esc(t("market.priceCheck"))}</h2>
      <p class="th-card__subtitle">${esc(t("market.priceCheckNote"))}</p>
      ${tiles}${qc}</section>`;
  }

  function nearbyCard(r) {
    const order = ["transport", "education", "amenities", "safety", "projects"];
    const groups = order.map((id) => ({ id, title: t(`nearby.groups.${id}`), rows: [] }));
    const lang = THI18n.lang;
    for (const { feature, value } of r.nearby) {
      const d = THFeatures.FEATURES[feature];
      if (!d || d.format === "none" || value == null) continue;
      if ((d.format === "index" || d.format === "count" && /score/.test(feature)) && !value) continue;   // 0 = no data
      const gIdx = order.indexOf(d.group);
      if (gIdx < 0 || groups[gIdx].rows.length >= 5) continue;
      if (groups[gIdx].rows.some((x) => x.label === d[lang])) continue;   // de-duplicate synonyms
      const v = THFeatures.formatValue(feature, value, { lang, areaUnitLabel: L10N(state.city.areaUnitLabel), currency: state.city.currency });
      if (!v) continue;
      groups[gIdx].rows.push({ key: feature, label: d[lang] || d.en, icon: d.icon, value: v });
    }
    return groups.some((g) => g.rows.length) ? UI.nearby(groups) : "";
  }

  /* Highlight a nearby feature: distance → ring at that radius; count within X m → that radius */
  function highlightFeature(feature) {
    if (!state.loc) return;
    const v = state.last.nearby.find((n) => n.feature === feature)?.value;
    let radius = null;
    if (/_m$/.test(feature) && isFinite(v)) radius = v;
    else { const m = feature.match(/(\d+)(m|km)$/); if (m) radius = +m[1] * (m[2] === "km" ? 1000 : 1); }
    if (!radius) return;
    if (layers.highlight) map.removeLayer(layers.highlight);
    const color = getComputedStyle(document.documentElement).getPropertyValue("--th-primary").trim();
    layers.highlight = L.circle([state.loc.lat, state.loc.lon], { radius, color, weight: 2, dashArray: "6 6", fillOpacity: 0.06 }).addTo(map);
    map.fitBounds(layers.highlight.getBounds(), { padding: [40, 40], animate: !reducedMotion() });
  }

  function bindResultActions() {
    const root = $("#results");
    root.querySelector("[data-action=share]")?.addEventListener("click", share);
    root.querySelector("[data-action=compare]")?.addEventListener("click", addToCompare);
    root.querySelector("[data-action=report]")?.addEventListener("click", printReport);
  }

  /* ── Market context (NYC: nearby sales + ZIP trend) ─────────────────── */
  async function loadMarket(input) {
    const city = state.city;
    const slot = $("#market");
    if (!slot || !city.api.nearbySales) return;
    const ar = THI18n.lang === "ar";
    slot.innerHTML = `<section class="th-card"><h2 class="th-card__title">${esc(t("market.recent"))}</h2><div class="th-stack" id="salesList">
      <span class="th-skeleton th-skel-line"></span><span class="th-skeleton th-skel-line"></span><span class="th-skeleton th-skel-line"></span></div></section>
      <section class="th-card" id="trendCard"><h2 class="th-card__title">${esc(t("market.trend"))}</h2>
      <span class="th-skeleton" style="block-size:64px"></span></section>`;
    try {
      const d = await THApi.request(`${city.api.nearbySales}?lat=${input.lat}&lon=${input.lon}&limit=6`);
      const fmtDate = (s) => new Intl.DateTimeFormat(ar ? "ar-SA-u-nu-latn-ca-gregory" : "en-US", { year: "numeric", month: "short" }).format(new Date(s));
      $("#salesList").outerHTML = `<div class="th-sales">${(d.nearby || []).slice(0, 6).map((s) => `
        <div class="th-sale"><span class="th-sale__addr"><bdi>${esc(s.address)}</bdi></span><span class="th-sale__price"><bdi>${esc(UI.money(s.sale_price, city.currency))}</bdi></span>
        <span class="th-sale__meta"><bdi>${esc(fmtDate(s.sale_date))}</bdi> · <bdi>${esc(THFeatures.formatValue("dist_park_m", s.distance_m, { lang: THI18n.lang }))}</bdi> · ${esc(s.bldgclass)} · <bdi>${esc(UI.number(s.gross_square_feet))} ${esc(L10N(city.areaUnitLabel))}</bdi></span></div>`).join("")}</div>`;
    } catch (_) { $("#salesList") && ($("#salesList").innerHTML = UI.errorBanner(t("error.network"), { retry: false })); }
    if (!city.api.comps) { $("#trendCard")?.remove(); return; }
    try {
      const c = await THApi.request(`${city.api.comps}?lat=${input.lat}&lon=${input.lon}`);
      const card = $("#trendCard");
      if (!card) return;
      if (!c.available || !c.trend || c.trend.length < 3) { card.remove(); return; }
      const zip = city.zipLabel ? L10N(city.zipLabel).replace("{zip}", c.summary.zip_code) : c.summary.zip_code;
      card.innerHTML = `<h2 class="th-card__title">${esc(t("market.trendIn", { area: zip }))}</h2>
        ${sparkline(c.trend.map((p) => p.median))}
        <div class="th-trend__labels"><bdi>${esc(c.trend[0].month)}</bdi><bdi>${esc(c.trend[c.trend.length - 1].month)}</bdi></div>
        <p class="th-card__subtitle" style="margin:var(--th-space-3) 0 0">${esc(t("market.medianSource", { value: UI.money(c.summary.median_price, city.currency), source: c.summary.source }))}</p>`;
    } catch (_) { $("#trendCard")?.remove(); }
  }
  function sparkline(values) {
    const w = 300, h = 64, min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
    const pts = values.map((v, i) => [(i / (values.length - 1)) * w, h - 4 - ((v - min) / span) * (h - 8)]);
    const line = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    return `<svg class="th-trend" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="${esc(t("market.trendAria"))}">
      <path class="th-trend__area" d="${line} L${w} ${h} L0 ${h} Z"/><path class="th-trend__line" d="${line}"/></svg>`;
  }

  /* ── Share / compare / report ──────────────────────────────────────── */
  function shareUrl() {
    const q = new URLSearchParams({ city: state.city.id, lang: THI18n.lang });
    if (state.loc) { q.set("lat", state.loc.lat.toFixed(6)); q.set("lon", state.loc.lon.toFixed(6)); }
    if (state.type) q.set("type", state.type);
    for (const [k, v] of Object.entries(state.values)) if (v !== "" && v != null) q.set(k, v);
    if (state.last) q.set("autorun", "1");
    return `${location.origin}${location.pathname}?${q}`;
  }
  function syncUrl(replace) { history[replace ? "replaceState" : "pushState"](null, "", shareUrl()); }
  async function share() {
    const url = shareUrl();
    try {
      if (navigator.share && isMobile()) await navigator.share({ title: "THAMAN", url });
      else { await navigator.clipboard.writeText(url); UI.toast(t("result.copied")); }
    } catch (_) {}
  }

  function loadCompare() { try { return JSON.parse(sessionStorage.getItem("th-compare") || "[]"); } catch (_) { return []; } }
  function saveCompare() { try { sessionStorage.setItem("th-compare", JSON.stringify(state.compare)); } catch (_) {} }
  function addToCompare() {
    const r = state.last;
    if (!r) return;
    const entry = { city: state.city.id, place: state.loc.label, type: state.type, area: r.area, prediction: r.prediction, ppu: r.price_per_unit, currency: r.currency };
    if (!state.compare.some((c) => c.city === entry.city && c.place === entry.place && c.type === entry.type && c.prediction === entry.prediction)) {
      state.compare.push(entry);
      saveCompare();
    }
    openCompare();
  }
  function openCompare() {
    const ar = THI18n.lang === "ar";
    const rows = state.compare.map((c) => {
      const city = THCities.get(c.city);
      const type = city.propertyTypes.find((p) => p.id === c.type);
      return `<tr><td><bdi>${esc(c.place)}</bdi><br><span class="th-xs th-muted">${esc(L10N(city.name))} · ${esc(L10N(type?.label))}</span></td>
        <td class="th-num"><bdi>${esc(UI.number(c.area))} ${esc(L10N(city.areaUnitLabel))}</bdi></td>
        <td class="th-num"><bdi>${esc(UI.money(c.ppu, c.currency))}</bdi></td>
        <td class="th-num"><bdi>${esc(UI.money(c.prediction, c.currency))}</bdi></td></tr>`;
    }).join("");
    const body = state.compare.length < 2 && !rows ? `<p class="th-muted">${esc(t("compare.empty"))}</p>` :
      `<table class="th-compare-table"><thead><tr><th>${esc(t("form.location"))}</th><th>${esc(t("result.area"))}</th>
        <th>${esc(t("compareCols.perUnit"))}</th><th>${esc(t("compareCols.value"))}</th></tr></thead><tbody>${rows}</tbody></table>
        ${state.compare.length < 2 ? `<p class="th-muted th-sm" style="margin-block-start:var(--th-space-3)">${esc(t("compare.empty"))}</p>` : ""}`;
    const d = UI.modal({ title: t("compare.title"), body,
      actions: `<button type="button" class="th-btn th-btn--ghost" id="cmpClear">${esc(t("compare.clear"))}</button><button type="button" class="th-btn th-btn--primary" data-close>${esc(t("close"))}</button>` });
    d.querySelector("#cmpClear").addEventListener("click", () => { state.compare = []; saveCompare(); d.close(); });
  }

  function printReport() {
    const r = state.last;
    if (!r) return;
    const city = state.city;
    const lang = THI18n.lang;
    r.currency_label = L10N(city.currencyLabel);
    r.area_unit_label = L10N(city.areaUnitLabel);
    const date = new Intl.DateTimeFormat(lang === "ar" ? "ar-SA-u-nu-latn-ca-gregory" : "en-GB", { dateStyle: "long" }).format(new Date());
    const type = city.propertyTypes.find((p) => p.id === state.type);
    const rows = [
      [t("form.location"), `${state.loc.label} · ${state.loc.sub}`],
      [t("form.type"), L10N(type?.label)],
      ...[...city.fields, ...city.moreFields].filter((f) => state.values[f.id] !== "" && state.values[f.id] != null && f.kind !== "select")
        .map((f) => [f.kind === "bldgclass" ? t("form.bldgclass") : fieldLabel(f), `${state.values[f.id]} ${f.unitKey ? unitFor(f) : ""}`.trim()]),
    ];
    const descMap = Object.fromEntries(r.shap.map((s) => [s.feature, s.description]));
    const rep = $("#report");
    rep.setAttribute("dir", document.dir);
    rep.innerHTML = `
      <div class="th-report__head">${THBrand.logo({ variant: "full", size: 28 })}
        <div class="th-report__meta"><div><bdi>${esc(L10N(city.name))}</bdi></div><div>${esc(t("report.generated"))}: <bdi>${esc(date)}</bdi></div></div></div>
      <h1 class="th-report__title">${esc(t("report.title"))}</h1>
      ${UI.resultCard(r)}
      <div class="th-report__map" id="reportMap"></div>
      ${r.shap.length && r.base_value != null ? UI.shapChart({ items: r.shap, base: r.base_value, prediction: r.prediction, currency: r.currency, describe: (f, v) => describeFeature(f, v, descMap[f]) }) : ""}
      <section class="th-card"><h2 class="th-card__title">${esc(t("report.features"))}</h2>
        <table class="th-report__table"><tbody>${rows.map(([k, v]) => `<tr><td>${esc(k)}</td><td><bdi>${esc(v)}</bdi></td></tr>`).join("")}</tbody></table></section>
      <p class="th-report__foot">${esc(t("report.disclaimer"))}</p>`;
    rep.querySelectorAll(".th-shap__fill").forEach((f) => { f.style.inlineSize = (f.dataset.w || 0) + "%"; });
    // Map snapshot: move the live map into the report while printing, then restore
    const mapEl = $("#map"), home = mapEl.parentNode, next = mapEl.nextSibling;
    const view = { c: map.getCenter(), z: map.getZoom() };
    $("#reportMap").appendChild(mapEl);
    map.invalidateSize({ animate: false });
    map.setView([state.loc.lat, state.loc.lon], 15, { animate: false });
    const restore = () => {
      home.insertBefore(mapEl, next);
      map.invalidateSize({ animate: false });
      map.setView(view.c, view.z, { animate: false });
      window.removeEventListener("afterprint", restore);
    };
    const theme = document.documentElement.dataset.theme;
    document.documentElement.dataset.theme = "light";   // reports always print light
    const restoreTheme = () => { document.documentElement.dataset.theme = theme; window.removeEventListener("afterprint", restoreTheme); };
    window.addEventListener("afterprint", restore);
    window.addEventListener("afterprint", restoreTheme);
    setTimeout(() => window.print(), 900);   // let tiles load
  }

  /* ── Map layers (overlays + activity) ──────────────────────────────── */
  const RAMP = () => Array.from({ length: 7 }, (_, i) =>
    getComputedStyle(document.documentElement).getPropertyValue(`--th-ramp-${i + 1}`).trim());
  function quantileBreaks(values) {
    const v = values.filter((x) => isFinite(x)).sort((a, b) => a - b);
    if (!v.length) return null;
    return Array.from({ length: 6 }, (_, i) => v[Math.floor(((i + 1) / 7) * (v.length - 1))]);
  }
  function rampColor(value, breaks, invert) {
    const ramp = RAMP();
    if (!isFinite(value) || !breaks) return null;
    let i = breaks.findIndex((b) => value <= b);
    if (i < 0) i = 6;
    return ramp[invert ? 6 - i : i];
  }
  function fmtOverlay(o, v) {
    if (v == null || !isFinite(v)) return t("map.noData");
    const loc = THI18n.lang === "ar" ? "ar-SA-u-nu-latn" : "en-US";
    const n = (x, d = 0) => new Intl.NumberFormat(loc, { maximumFractionDigits: d }).format(x);
    const city = state.city;
    switch (o.fmt) {
      case "currency": return UI.money(v, city.currency);
      case "pct": return `${v > 0 ? "+" : ""}${n(v * 100)}%`;
      case "distance": return THFeatures.formatValue("dist_park_m", v, { lang: THI18n.lang });
      case "signed": return `${v > 0 ? "+" : ""}${n(v)}`;
      case "years": return `${n(v)} ${t("unit.years")}`;
      case "rate": case "dec1": return n(v, 1);
      case "dec2": return n(v, 2);
      default: return n(v);
    }
  }

  function renderLayersMenu() {
    const city = state.city;
    const opt = (id, label, ic, checked, role = "menuitemradio") =>
      `<button type="button" class="th-layer-opt" role="${role}" data-layer="${id}" aria-checked="${checked}">${icon(ic, { size: 16 })}<span>${esc(label)}</span></button>`;
    const byGroup = (g) => city.overlays.filter((o) => o.group === g).map((o) => opt(o.id, L10N(o.label), "map-pin", state.overlay === o.id)).join("");
    $("#layersMenu").innerHTML =
      opt("none", t("map.layerNone"), "x", state.overlay === "none") +
      `<p class="th-layers__title">${esc(t("map.groups.price"))}</p>${byGroup("price")}` +
      `<p class="th-layers__title">${esc(t("map.groups.activity"))}</p>` +
      city.activity.map((a) => opt("act:" + a.id, L10N(a.label), a.kind === "heatmap" ? "flame" : "map-pin", state.activity.has(a.id), "menuitemcheckbox")).join("") +
      `<p class="th-layers__title">${esc(t("map.groups.area"))}</p>${byGroup("area")}`;
    $("#layersMenu").querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => {
      const id = b.dataset.layer;
      if (id.startsWith("act:")) toggleActivity(id.slice(4));
      else setOverlay(id);
      renderLayersMenu();
    }));
  }

  async function setOverlay(id) {
    state.overlay = id;
    if (layers.choropleth) { map.removeLayer(layers.choropleth); layers.choropleth = null; }
    const legend = $("#legend");
    if (id === "none") { legend.hidden = true; return; }
    const city = state.city;
    const o = city.overlays.find((x) => x.id === id);
    const g = await loadGeo(city);
    if (state.overlay !== id || state.city !== city) return;
    const values = g.geojson.features.map((f) => +f.properties[o.key]).filter((v) => isFinite(v));
    const breaks = quantileBreaks(values);
    const border = getComputedStyle(document.documentElement).getPropertyValue("--th-choropleth-border").trim();
    const red = getComputedStyle(document.documentElement).getPropertyValue("--th-danger").trim();
    layers.choropleth = L.geoJSON(g.geojson, {
      renderer: canvas,
      style: (f) => {
        const v = +f.properties[o.key];
        const fill = rampColor(v, breaks, o.invert);
        // No data for this overlay → red dashed outline + faint red tint (unavailable area)
        return fill ? { color: border, weight: 1, fillColor: fill, fillOpacity: 0.55 }
                    : { color: red, weight: 1.5, dashArray: "4 4", opacity: 0.8, fillColor: red, fillOpacity: 0.08 };
      },
      onEachFeature: (f, lyr) => lyr.bindTooltip(
        `<div class="th-popup__title"><bdi>${esc(areaName(f.properties))}</bdi></div><div class="th-popup__meta">${esc(L10N(o.label))}: <bdi>${esc(fmtOverlay(o, +f.properties[o.key]))}</bdi></div>`,
        { sticky: true, direction: "top", className: "th-tooltip" }),
    }).addTo(map);
    if (marker) marker.setZIndexOffset(1000);
    const min = Math.min(...values), max = Math.max(...values);
    legend.hidden = false;
    legend.innerHTML = `<p class="th-legend__title">${esc(L10N(o.label))}</p><div class="th-legend__bar"></div>
      <div class="th-legend__labels"><bdi>${esc(fmtOverlay(o, o.invert ? max : min))}</bdi><bdi>${esc(fmtOverlay(o, o.invert ? min : max))}</bdi></div>
      <div class="th-legend__nodata"><span class="th-legend__swatch"></span>${esc(t("map.noData"))}</div>`;
  }

  async function toggleActivity(id) {
    const city = state.city;
    if (state.activity.has(id)) {
      state.activity.delete(id);
      if (layers[id]) { map.removeLayer(layers[id]); layers[id] = null; }
      if (id === "sales") map.off("moveend", refreshSales);
      return;
    }
    state.activity.add(id);
    const ar = THI18n.lang === "ar";
    const col = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
    if (id === "heatmap") {
      const d = await THApi.request(city.api.layers.heatmap);
      const pts = d.ntas || d.districts || [];
      const vals = pts.map((p) => p.median_psf ?? p.median_psqm);
      const breaks = quantileBreaks(vals);
      layers.heatmap = L.layerGroup(pts.map((p) => {
        const v = p.median_psf ?? p.median_psqm;
        const n = p.sale_count ?? p.deed_count;
        return L.circleMarker([p.lat, p.lon], {
          renderer: canvas, radius: 6 + 18 * Math.sqrt(p.activity_norm || 0), weight: 1, color: col("--th-white"),
          fillColor: rampColor(v, breaks) || col("--th-primary"), fillOpacity: 0.8,
        }).bindPopup(`<div class="th-popup__title"><bdi>${esc(p.name || p.district_ar)}</bdi></div>
          <div class="th-popup__meta">${esc(t("market.sales", { n, period: d.period }))}</div>
          <div><bdi>${esc(UI.money(v, city.currency))}</bdi> / ${esc(L10N(city.areaUnitLabel))}</div>`);
      })).addTo(map);
    } else if (id === "listings") {
      const d = await THApi.request(city.api.layers.listings);
      const breaks = quantileBreaks(d.features.map((f) => f.properties.price_per_sqm));
      layers.listings = L.layerGroup(d.features.map((f) => {
        const p = f.properties, [lon, lat] = f.geometry.coordinates;
        return L.circleMarker([lat, lon], { renderer: canvas, radius: 4, weight: 1, color: col("--th-white"), fillColor: rampColor(p.price_per_sqm, breaks), fillOpacity: 0.9 })
          .bindPopup(`<div class="th-popup__title"><bdi>${esc(ar ? p.type_ar : p.type_en)} · ${esc(p.district)}</bdi></div>
            <div><bdi>${esc(UI.money(p.price_sar, city.currency))}</bdi></div>
            <div class="th-popup__meta"><bdi>${esc(UI.number(p.area_sqm))} ${esc(L10N(city.areaUnitLabel))}</bdi> · <bdi>${esc(UI.money(p.price_per_sqm, city.currency))}</bdi>/${esc(L10N(city.areaUnitLabel))}</div>
            ${p.url ? `<a href="${esc(p.url)}" target="_blank" rel="noopener">${esc(t("market.viewListing"))}</a>` : ""}`);
      })).addTo(map);
    } else if (id === "sales") {
      layers.sales = L.layerGroup().addTo(map);
      map.on("moveend", refreshSales);
      refreshSales();
    }
    if (marker) marker.setZIndexOffset(1000);
  }

  /* NYC recent-sales markers by 0.05° tile for the current viewport */
  const salesCache = new Map();
  async function refreshSales() {
    if (!layers.sales) return;
    const city = state.city;
    if (map.getZoom() < 13) { layers.sales.clearLayers(); return; }
    const b = map.getBounds(), { tile: TILE, minLat: MINLAT, minLon: MINLON } = city.api.salesGrid;
    const tiles = [];
    for (let ty = Math.floor((b.getSouth() - MINLAT) / TILE); ty <= Math.floor((b.getNorth() - MINLAT) / TILE); ty++)
      for (let tx = Math.floor((b.getWest() - MINLON) / TILE); tx <= Math.floor((b.getEast() - MINLON) / TILE); tx++) tiles.push([tx, ty]);
    const all = await Promise.all(tiles.slice(0, 16).map(async ([tx, ty]) => {
      const k = tx + ":" + ty;
      if (!salesCache.has(k)) salesCache.set(k, THApi.request(`${city.api.layers.sales}?tx=${tx}&ty=${ty}`).then((d) => d.sales || []).catch(() => []));
      return salesCache.get(k);
    }));
    if (!layers.sales) return;
    layers.sales.clearLayers();
    const tok = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
    all.flat().forEach((s) => L.circleMarker([s.latitude, s.longitude], { renderer: canvas, radius: 5, weight: 2, color: tok("--th-white"), fillColor: tok("--th-primary"), fillOpacity: 1 })
      .bindPopup(`<div class="th-popup__title"><bdi>${esc(s.address)}</bdi></div><div><bdi>${esc(UI.money(s.sale_price, city.currency))}</bdi></div>
        <div class="th-popup__meta"><bdi>${esc(s.sale_date)}</bdi> · ${esc(s.bldgclass)}</div>`).addTo(layers.sales));
  }
  function clearLayers() {
    ["choropleth", "heatmap", "sales", "listings", "highlight"].forEach((k) => { if (layers[k]) { map.removeLayer(layers[k]); layers[k] = null; } });
    map.off("moveend", refreshSales);
    state.overlay = "none";
    state.activity.clear();
    $("#legend").hidden = true;
  }

  /* ── Coverage mask: red tint + dashed red border outside the city ──── */
  const WORLD = [[90, -180], [90, 180], [-90, 180], [-90, -180]];
  async function drawCoverageMask(city) {
    if (layers.mask) { map.removeLayer(layers.mask); layers.mask = null; }
    let holes = [];
    if (city.coverage.outline) {
      try {
        const gj = await THApi.request(city.coverage.outline);
        const geom = gj.geometry || gj.features?.[0]?.geometry || gj;
        const polys = geom.type === "Polygon" ? [geom.coordinates] : geom.coordinates;
        holes = polys.map((p) => p[0].map(([lng, lat]) => [lat, lng]));
      } catch (_) { holes = []; }
    }
    if (!holes.length) {
      const [[s, w], [n, e]] = city.coverage.bbox;
      holes = [[[s, w], [n, w], [n, e], [s, e]]];
    }
    if (state.city !== city) return;
    const css = getComputedStyle(document.documentElement);
    const red = css.getPropertyValue("--th-danger").trim();
    layers.mask = L.layerGroup([
      L.polygon([WORLD, ...holes], { pane: "coverage", stroke: false, fillColor: red, fillOpacity: 0.22, interactive: false }),
      ...holes.map((h) => L.polygon(h, { pane: "coverage", color: red, weight: 2, opacity: 0.75, dashArray: "6 5", fill: false, interactive: false })),
    ]).addTo(map);
  }

  /* ── City switching ────────────────────────────────────────────────── */
  function setCity(id, { initial = false } = {}) {
    const city = THCities.get(id);
    if (state.city === city && !initial) return;
    state.city = city;
    state.loc = null; state.last = null; state.type = null; state.values = {};
    if (state.busy) state.busy.abort();
    removeMarker();
    clearLayers();
    citySeg.select(city.id);
    map.setMinZoom(city.minZoom); map.setMaxZoom(city.maxZoom);
    map.setMaxBounds(null);
    if (initial || reducedMotion()) map.setView(city.center, city.zoom, { animate: false });
    else map.flyTo(city.center, city.zoom, { duration: 0.9 });
    setTimeout(() => map.setMaxBounds(city.maxBounds), initial ? 0 : 950);
    try { localStorage.setItem("th-city", city.id); } catch (_) {}
    document.title = `THAMAN · ${L10N(city.name)}`;
    // Skeleton while the panel resets (§4.1)
    $("#form").innerHTML = UI.formSkeleton().replace(/^<section class="th-card th-stack"[^>]*>|<\/section>$/g, "");
    $("#results").innerHTML = "";
    renderIntro();
    renderLayersMenu();
    drawCoverageMask(city);
    loadGeo(city).then(() => {   // a pin placed before the outlines arrived gets its area name now
      if (state.city === city && state.loc && /^-?\d/.test(state.loc.label)) {
        const props = findArea(city, state.loc.lat, state.loc.lon);
        if (props) { state.loc.label = areaName(props); renderLocationLine(); }
      }
    }).catch(() => {});
    requestAnimationFrame(() => { renderForm(); if (!initial) syncUrl(true); });
  }

  /* ── Language & theme ──────────────────────────────────────────────── */
  async function setLang(lang) {
    if (lang === THI18n.lang) return;
    const values = state.loc ? readFormSilently() : state.values;
    await THI18n.load(lang);
    try { localStorage.setItem("th-lang", lang); } catch (_) {}
    state.values = values;
    if (state.loc) {   // re-resolve the area name in the new language
      const props = findArea(state.city, state.loc.lat, state.loc.lon);
      if (props) state.loc.label = areaName(props);
      state.loc.sub = state.city.regions && state.loc.region ? L10N(state.city.regions[state.loc.region]) : L10N(state.city.name);
    }
    document.title = `THAMAN · ${L10N(state.city.name)}`;
    renderChrome(); renderSearch(); renderIntro(); renderForm(); renderLayersMenu();
    if (state.overlay !== "none") setOverlay(state.overlay);
    renderResults({ animate: false });
    if (state.lastInput && state.last) loadMarket(state.lastInput);
    if (marker) marker.setIcon(pinIcon());
    map.invalidateSize();
    syncUrl(true);
  }
  function readFormSilently() {
    const v = {};
    [...state.city.fields, ...state.city.moreFields].forEach((f) => { const el = $("#f-" + f.id); if (el) v[f.id] = el.value; });
    return v;
  }
  let ready = false;
  document.addEventListener("th:theme", () => {
    if (!ready) return;   // initial theme is applied before strings load
    renderChrome();
    if (state.city) drawCoverageMask(state.city);
    if (state.overlay !== "none") setOverlay(state.overlay);
  });

  /* ── Controls ──────────────────────────────────────────────────────── */
  function bindControls() {
    $("#zoomIn").addEventListener("click", () => map.zoomIn());
    $("#zoomOut").addEventListener("click", () => map.zoomOut());
    $("#locate").addEventListener("click", () => {
      if (!navigator.geolocation) return UI.toast(t("map.locateFail"), { kind: "warning" });
      navigator.geolocation.getCurrentPosition(
        (p) => setLocation(p.coords.latitude, p.coords.longitude, { zoom: 16 }),
        () => UI.toast(t("map.locateFail"), { kind: "warning" }), { timeout: 8000 });
    });
    const lb = $("#layersBtn"), menu = $("#layersMenu");
    lb.addEventListener("click", () => { const open = menu.hidden; menu.hidden = !open; lb.setAttribute("aria-expanded", String(open)); if (open) menu.querySelector("[aria-checked=true]")?.focus(); });
    document.addEventListener("click", (e) => { if (!menu.hidden && !e.target.closest("#layersMenu, #layersBtn")) { menu.hidden = true; lb.setAttribute("aria-expanded", "false"); } });
    menu.addEventListener("keydown", (e) => {
      const items = [...menu.querySelectorAll("[data-layer]")], i = items.indexOf(document.activeElement);
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); items[(i + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus(); }
      if (e.key === "Escape") { menu.hidden = true; lb.setAttribute("aria-expanded", "false"); lb.focus(); }
    });
    document.querySelectorAll(".th-lang button").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.lang)));
    $("#themeToggle").addEventListener("click", () => UI.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
    map.on("click", (e) => setLocation(e.latlng.lat, e.latlng.lng, { fly: false }));
  }

  /* ── URL params (incl. legacy share links: lng, rtype, bldg, sqft) ─── */
  function applyUrl(q) {
    const city = state.city;
    let type = q.get("type") || q.get("bldg");
    if (!type && q.get("rtype")) type = city.propertyTypes.find((p) => p.api === q.get("rtype"))?.id;
    if (type && city.propertyTypes.some((p) => p.id === type.toUpperCase() || p.id === type)) state.type = city.propertyTypes.find((p) => p.id === type.toUpperCase() || p.id === type).id;
    else if (type && city.moreFields.some((f) => f.kind === "bldgclass")) state.values.bldgclass = type.toUpperCase();
    for (const f of [...city.fields, ...city.moreFields]) {
      const v = q.get(f.id) ?? (f.id === "area" ? q.get("sqft") : null);   // sqft = legacy NYC share links
      if (v != null && v !== "") state.values[f.id] = v;
    }
    renderForm();
    const lat = parseFloat(q.get("lat")), lon = parseFloat(q.get("lon") ?? q.get("lng"));
    return isFinite(lat) && isFinite(lon) ? { lat, lon } : null;
  }

  /* ── PWA: register the (network-first) service worker ─────────────── */
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/ui/sw.js").catch(() => {});

  /* ── Boot ──────────────────────────────────────────────────────────── */
  let sheet;
  (async function init() {
    const q = new URLSearchParams(location.search);
    let saved = {};
    try { saved = { lang: localStorage.getItem("th-lang"), city: localStorage.getItem("th-city") }; } catch (_) {}
    UI.initTheme();
    if (q.get("theme")) UI.setTheme(q.get("theme") === "dark" ? "dark" : "light", false);
    await THI18n.load(q.get("lang") || saved.lang || "en");
    sheet = UI.bottomSheet($("#panel"));
    ready = true;
    renderChrome();
    renderSearch();
    bindControls();
    setCity(THCities.CITIES[q.get("city")] ? q.get("city") : (saved.city && THCities.CITIES[saved.city] ? saved.city : THCities.DEFAULT_CITY), { initial: true });
    await new Promise((r) => requestAnimationFrame(r));
    const pt = applyUrl(q);
    if (pt) {
      await loadGeo(state.city).catch(() => {});   // area names (and NYC coverage) before placing the pin
      if (setLocation(pt.lat, pt.lon, { fly: false })) {
        map.setView([pt.lat, pt.lon], 15, { animate: false });
        if (q.get("autorun") === "1") estimate();
      }
    }
  })();
})();
