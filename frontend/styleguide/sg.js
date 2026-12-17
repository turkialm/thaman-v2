// Styleguide: every shared component, every state, light/dark × EN/AR (spec v2 Phase 3).
import { h, replace } from "../shared/ui/dom.js";
import { icon } from "../shared/ui/icons.js";
import { load, t, current as lang } from "../shared/ui/i18n.js";
import { logo, mark } from "../shared/ui/logo.js";
import { segmented, chips, field, numberInput, stepper, button } from "../shared/ui/controls.js";
import { moneyNode, num, useSvgSign, unitLabel } from "../shared/ui/format.js";
import { resultCard } from "../shared/ui/result.js";
import { shapChart } from "../shared/ui/shap.js";
import { nearby } from "../shared/ui/nearby.js";
import { skeleton, emptyState, errorBanner, modal } from "../shared/ui/feedback.js";
import { search } from "../shared/ui/search.js";
import { topbar, initTheme, setTheme } from "../shared/ui/topbar.js";
import { CITIES as CITY_CFG, cityIds } from "../shared/cities.js";
import { describe as featureInfo, formatValue, FEATURES } from "../shared/features.js";
import { getMeta } from "../app/api.js";

// Sample data comes from city config + /meta (no city facts in this file)
const CITIES = await Promise.all(cityIds.map(async (id) => ({ ...CITY_CFG[id], meta: await getMeta(CITY_CFG[id]) })));
CITIES.filter((c) => c.meta.currency_svg_sign).forEach((c) => useSvgSign(c.currency));
const unitOf = (c) => unitLabel(c.unit, lang());
const sec = (title, note, ...body) => h("section", { class: "sg-section" }, h("h2", {}, title), note && h("p", {}, note), body);
const cell = (cap, ...node) => h("div", { class: "sg-cell" }, h("span", { class: "sg-cap" }, cap), node);

function sample(city) {
  return { prediction: 1640100, low: 1384408, high: 1895791, currency: city.currency, area_unit: city.unit,
    area: 300, price_per_unit: 5467, medape: city.meta.model.medape, target: "log", base_value: 1156033,
    shap: [["district_type_lag1q_psqm", 10005, 0.143], ["district_lag_momentum", 120, -0.087], ["dist_metro_m", 450, 0.061],
      ["area_sqm", 300, -0.032], ["dist_mall_m", 900, 0.021], ["commercial_count_1km", 34, 0.014], ["dist_park_m", 1300, -0.009],
      ["air_quality_score", 62, -0.004], ["bus_stops_500m", 6, 0.003], ["dist_school_m", 400, 0.002]]
      .map(([feature, value, contribution]) => ({ feature, value, contribution })) };
}
const describe = (city) => (feature, value) => {
  const d = featureInfo(feature, lang());
  return { label: d.label, icon: d.icon, valueText: formatValue(feature, value,
    { lang: lang(), areaUnitLabel: unitOf(city), currency: city.currency }) };
};

function brandSection() {
  return sec(t("sg.logo"), t("sg.logoNote"), h("div", { class: "sg-grid" },
    cell("Full", logo({ variant: "full", size: 32 })), cell("Compact", logo({ variant: "compact" })),
    cell("Icon 20 / 28 / 40", h("div", { class: "sg-row" }, [20, 28, 40].map((s) => logo({ variant: "icon", size: s })))),
    cell("Mono", h("div", { class: "sg-dark-tile" }, logo({ variant: "full", mono: true })))));
}

function colourSection() {
  const names = ["primary-900", "primary", "primary-500", "primary-100", "accent", "accent-hover", "accent-text", "accent-100",
    "pos", "pos-100", "neg", "neg-100", "warn", "warn-100", "bg", "surface", "surface-2", "border", "border-input", "text", "text-muted", "focus"];
  const sw = (n) => { const i = h("i"); i.style.background = `var(--th-${n})`; return h("div", { class: "sg-swatch" }, i, h("code", {}, `--th-${n}`)); };
  return sec(t("sg.colour"), t("sg.colourNote"), h("div", { class: "sg-grid", style: { gridTemplateColumns: "repeat(auto-fill,minmax(130px,1fr))" } }, names.map(sw)),
    h("div", { style: { marginBlockStart: "var(--th-s6)" } }, cell("cividis ramp (low → high)", h("div", { class: "sg-ramp" }))));
}

function typeSection() {
  const c = CITIES[CITIES.length - 1];
  return sec(t("sg.type"), t("sg.typeNote"), h("div", { class: "th-stack" },
    h("p", { class: "th-display" }, moneyNode(1640100, c.currency, lang())),
    h("p", { class: "th-display" }, moneyNode(1429859, CITIES[0].currency, lang())),
    h("p", { class: "th-h1" }, t("landing.title")), h("p", { class: "th-h2" }, t("shap.title")),
    h("p", { class: "th-h3" }, t("form.title")), h("p", { class: "th-body" }, t("landing.lead")),
    h("p", { class: "th-sm th-muted" }, t("form.optional")), h("p", { class: "th-xs th-muted" }, t("footer.disclaimer"))));
}

function buttonSection() {
  const states = [["Default", ""], ["Hover", "is-hover"], ["Pressed", "is-active"], ["Focus", "is-focus"], ["Disabled", "disabled"], ["Loading", "busy"]];
  const make = (variant, cls) => {
    const b = button(variant === "accent" ? t("form.submit") : variant, { variant, icon: variant === "accent" ? "sparkles" : null });
    if (cls === "disabled") b.disabled = true; else if (cls === "busy") b.setAttribute("aria-busy", "true"); else if (cls) b.classList.add(cls);
    return b;
  };
  return sec(t("sg.buttons"), "32 / 40 / 48", ["primary", "accent", "secondary", "ghost", "danger"].map((v) =>
    h("div", { class: "sg-row" }, states.map(([cap, cls]) => cell(cap, make(v, cls))))),
    h("div", { class: "sg-row" }, cell("sm", button("Small", { size: "sm" })), cell("md", button("Medium")),
      cell("lg", button(t("form.submit"), { variant: "accent", size: "lg", icon: "sparkles" }))));
}

function formSection() {
  const c = CITIES[CITIES.length - 1], unit = unitOf(c);
  const area = (cap, opts = {}) => {
    const f = field({ id: `sg-a-${cap}`, label: `${t("form.area")} · ${cap}`, help: t("form.optional"),
      control: numberInput({ id: `sg-a-${cap}`, value: opts.value ?? "", placeholder: 200, unit }) });
    const input = f.querySelector("input");
    if (opts.focus) input.classList.add("is-focus");
    if (opts.disabled) input.disabled = true;
    if (opts.error) f.setError(t("form.areaRange", { min: 20, max: num(20000, lang()), unit }));
    return f;
  };
  return sec(t("sg.form"), t("sg.formNote"), h("div", { class: "sg-grid" },
    area("Default"), area("Focus", { value: 300, focus: true }), area("Error", { value: 5, error: true }), area("Disabled", { disabled: true }),
    field({ id: "sg-floors", label: t("form.floors"), control: stepper({ id: "sg-floors", value: 2, label: t("form.floors") }) })),
    h("div", { style: { marginBlockStart: "var(--th-s6)" } }, chips(c.meta.property_types.map((p) => ({ value: p.id, label: t(`types.${p.id}`), icon: p.icon })),
      { value: c.meta.property_types[0].id, label: t("form.type") })));
}

function chromeSection() {
  const cities = CITIES.map((c) => ({ id: c.id, switchLabel: c.switch }));
  const bar = topbar({ cities, city: cities[0].id, links: [{ href: "#", icon: "bar-chart-3", key: "nav.analytics" }] });
  bar.style.borderRadius = "var(--th-r-lg)";
  return sec(t("sg.topbar"), t("sg.topbarNote"), bar,
    h("div", { style: { marginBlockStart: "var(--th-s6)", maxInlineSize: "440px" } },
      search({ fetchResults: async (q) => [{ primary: q, secondary: CITIES[0].name[lang()] }], onPick: () => {} })));
}

function resultSection() {
  const c = CITIES[CITIES.length - 1], r = sample(c);
  const card = resultCard(r, {});
  const conf = ["high", "medium", "low"].map((k) => h("span", { class: `th-conf th-conf--${k}` }, t(`result.conf.${k}`)));
  setTimeout(() => card.animate(), 50);
  return sec(t("sg.result"), t("sg.resultNote"), h("div", { class: "sg-grid sg-grid--wide" }, card,
    h("div", { class: "th-stack" }, cell(t("sg.confidence"), h("div", { class: "sg-row" }, conf)), cell(t("loading"), skeleton()))));
}

function explainSection() {
  const c = CITIES[CITIES.length - 1], chart = shapChart(sample(c), describe(c));
  setTimeout(() => chart.animate(), 50);
  const rows = ["dist_metro_m", "bus_stops_500m", "dist_school_m", "dist_park_m", "dist_mosque_m"].map((f, i) => {
    const d = FEATURES[f];
    return { group: d.group, feature: f, label: d[lang()], icon: d.icon, value: formatValue(f, [450, 6, 400, 1300, 120][i], { lang: lang() }) };
  });
  return sec(t("shap.title"), t("sg.shapNote"), h("div", { class: "sg-grid sg-grid--wide" }, chart, nearby(rows)));
}

function feedbackSection() {
  const c = CITIES[CITIES.length - 1];
  return sec(t("sg.feedback"), t("sg.feedbackNote"), h("div", { class: "sg-grid sg-grid--wide" },
    emptyState(c.meta.examples.map((e) => ({ label: t(`examples.${e.id}`) }))),
    h("div", { class: "th-stack" },
      errorBanner(t("error.network"), { onRetry: () => {} }),
      errorBanner(t("error.outside", { city: c.name[lang()] }), { kind: "warning" }),
      h("div", { class: "th-toast" }, icon("info"), h("span", {}, t("result.copied"))),
      skeleton("form"))));
}

function mapSection() {
  const c = CITIES[CITIES.length - 1];
  const btn = (ic, label, cls = "") => h("button", { type: "button", class: `th-map-btn ${cls}`, "aria-label": label }, icon(ic));
  const poi = (cat, ic) => { const s = h("span", { class: "th-poi" }, icon(ic, { size: 16 })); s.style.setProperty("--th-poi-color", `var(--th-cat-${cat})`); return s; };
  const legend = h("div", { class: "th-legend" }, h("p", { class: "th-legend__title" }, t("map.legendPrice", { unit: unitOf(c) })),
    h("div", { class: "th-legend__bar" }), h("div", { class: "th-legend__labels" }, moneyNode(692, c.currency, lang()), moneyNode(6437, c.currency, lang())));
  return sec(t("sg.map"), t("sg.mapNote"), h("div", { class: "sg-map th-map" },
    h("div", { class: "th-map-controls" }, h("div", { class: "th-map-btn-group" }, btn("plus", t("map.zoomIn")), btn("minus", t("map.zoomOut"), "is-hover")),
      btn("locate-fixed", t("map.locate")), btn("layers", t("map.layers"))),
    h("div", { class: "sg-markers" }, h("span", { class: "th-pin-marker" }, mark({ size: 36, outline: true })),
      poi("transit", "train-front"), poi("edu", "graduation-cap"), poi("health", "hospital"), poi("worship", "landmark"),
      [["sm", 8], ["md", 42], ["lg", 310]].map(([s, n]) => h("span", { class: `th-cluster th-cluster--${s}` }, n))),
    legend));
}

function overlaySection() {
  const open = button(t("compare.title"), { icon: "git-compare-arrows", onclick: () => modal({ title: t("compare.title"),
    body: h("p", { class: "th-muted" }, t("compare.empty")), actions: [button(t("close"), { variant: "primary", onclick: (e) => e.target.closest("dialog").close() })] }) });
  const phone = h("div", { class: "sg-phone" }, h("div", { class: "th-panel" }, h("button", { type: "button", class: "th-sheet-handle", "aria-label": t("sheet.half") }), skeleton()));
  return sec(t("sg.overlays"), t("sg.overlaysNote"), h("div", { class: "sg-row", style: { alignItems: "flex-start" } }, cell("Modal", open), cell(t("sg.sheet"), phone)));
}

function render() {
  replace(document.getElementById("sgLogo"), logo({ variant: "full", size: 32 }));
  replace(document.getElementById("sgBody"), brandSection(), colourSection(), typeSection(), buttonSection(), formSection(),
    chromeSection(), resultSection(), explainSection(), feedbackSection(), mapSection(), overlaySection());
}

function switches() {
  const theme = segmented([{ value: "light", label: "Light" }, { value: "dark", label: "Dark" }],
    { value: document.documentElement.dataset.theme, onChange: (v) => { setTheme(v); render(); }, label: "Theme", onLight: true });
  const lng = segmented([{ value: "en", label: "English · LTR" }, { value: "ar", label: "العربية · RTL" }],
    { value: lang(), onChange: (v) => load(v).then(render), label: "Language", onLight: true });
  replace(document.getElementById("sgSwitches"), theme, lng);
}

const q = new URLSearchParams(location.search);
initTheme();
if (q.get("theme")) setTheme(q.get("theme") === "dark" ? "dark" : "light", false);
await load(q.get("lang") === "ar" ? "ar" : "en");
switches();
render();
