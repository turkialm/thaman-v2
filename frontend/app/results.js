// Results panel: result card, "Why this price?", price check, nearby, market context.
import { h, replace, svg } from "../shared/ui/dom.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { money as moneyText, moneyNode, num, unitLabel } from "../shared/ui/format.js";
import { resultCard } from "../shared/ui/result.js";
import { shapChart } from "../shared/ui/shap.js";
import { nearby } from "../shared/ui/nearby.js";
import { errorBanner, skeleton } from "../shared/ui/feedback.js";
import { describe as featureInfo, formatValue, FEATURES } from "../shared/features.js";
import { request } from "./api.js";

const ZERO_MEANS_MISSING = ["currency", "dec1", "dec2", "index", "years"];

/** Label + icon + formatted value for a model feature. */
export function describer(meta) {
  return (feature, value) => {
    const d = featureInfo(feature, lang());
    const missing = value === 0 && ZERO_MEANS_MISSING.includes(d.format);
    return { label: d.label, icon: d.icon,
      valueText: missing ? "" : formatValue(feature, value, { lang: lang(), areaUnitLabel: unitLabel(meta.area_unit, lang()), currency: meta.currency }) };
  };
}

function priceCheck(r) {
  const x = r.extras || {};
  if (x.asking_price_total == null && !x.avm_qc) return null;
  const tiles = x.asking_price_total != null && h("div", { class: "th-pricecheck" },
    h("div", { class: "th-metric" }, h("span", { class: "th-metric__label" }, t("market.asking", { source: x.asking_price_source })),
      h("span", { class: "th-metric__value", "data-variable": "" }, moneyNode(x.asking_price_total, r.currency, lang()))),
    h("div", { class: "th-metric" }, h("span", { class: "th-metric__label" }, t("market.gap")),
      h("span", { class: "th-metric__value", "data-variable": "" }, h("bdi", {}, `${x.asking_spread_pct > 0 ? "+" : ""}${num(x.asking_spread_pct, lang(), 1)}%`))));
  const qc = x.avm_qc && h("div", { class: "th-qc" },
    h("span", { class: `th-conf th-conf--${x.avm_qc.confidence_score >= 80 ? "high" : x.avm_qc.confidence_score >= 70 ? "medium" : "low"}` },
      t("market.reliability", { score: x.avm_qc.confidence_score })),
    h("span", { class: `th-conf th-conf--${x.avm_qc.sparse_market ? "low" : "high"}` }, t("market.comps", { n: x.avm_qc.comparables_found })));
  return h("section", { class: "th-card", "data-variable": "" }, h("h2", { class: "th-card__title" }, t("market.priceCheck")),
    h("p", { class: "th-card__subtitle" }, t("market.priceCheckNote")), tiles, qc);
}

function nearbyRows(r, meta) {
  const seen = new Set(), count = {};
  return r.nearby.flatMap(({ feature, value }) => {
    const d = FEATURES[feature];
    if (!d || d.format === "none" || value == null || seen.has(d[lang()])) return [];
    if (["index"].includes(d.format) && !value) return [];
    const text = formatValue(feature, value, { lang: lang(), areaUnitLabel: unitLabel(meta.area_unit, lang()), currency: meta.currency });
    if (!text || (count[d.group] = (count[d.group] || 0) + 1) > 5) return [];
    seen.add(d[lang()]);
    return [{ group: d.group, feature, label: d[lang()], icon: d.icon, value: text }];
  });
}

/** Render everything for prediction r. actions = { onCompare, onShare, onNearby, onFeedback }. */
const explanation = (r, meta) => (r.shap.length && r.base_value != null ? shapChart(r, describer(meta))
  : r.explained === false ? h("div", { class: "th-shap-pending", "data-variable": "" }, skeleton()) : null);

export function renderResults(el, r, meta, input, actions) {
  const card = resultCard(r, actions), chart = explanation(r, meta);
  const rows = nearbyRows(r, meta);
  const market = h("div", { id: "market", class: "th-stack" });
  replace(el, card, chart, priceCheck(r), rows.length > 0 && nearby(rows, { onPick: (row) => actions.onNearby(row, r) }), market);
  card.animate(); if (chart && !chart.classList.contains("th-shap-pending")) chart.animate();
  loadMarket(market, meta, input, r);
}

/** Price-first flow: swap the explanation placeholder for the chart once the full response arrives. */
export function fillExplanation(el, r, meta) {
  const slot = el.querySelector(".th-shap-pending");
  if (!slot) return;
  const chart = explanation(r, meta);
  if (chart) { slot.replaceWith(chart); chart.animate(); } else slot.remove();
}

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export function scrollToResult(el) { el.querySelector(".th-result")?.scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" }); }

export function showLoading(el) { replace(el, skeleton()); }
export function showError(el, err, retry) { replace(el, errorBanner(err.status ? t("error.predict") : t("error.network"), { onRetry: retry })); }

/* ── Market context: only for cities whose meta lists these endpoints ── */
function sparkline(values) {
  const w = 300, hh = 64, lo = Math.min(...values), span = Math.max(...values) - lo || 1;
  const d = values.map((v, i) => `${i ? "L" : "M"}${((i / (values.length - 1)) * w).toFixed(1)} ${(hh - 4 - ((v - lo) / span) * (hh - 8)).toFixed(1)}`).join(" ");
  return svg(`<svg xmlns="http://www.w3.org/2000/svg" class="th-trend" viewBox="0 0 ${w} ${hh}" preserveAspectRatio="none" aria-hidden="true">
    <path class="th-trend__area" d="${d} L${w} ${hh} L0 ${hh} Z"/><path class="th-trend__line" d="${d}"/></svg>`);
}

async function loadMarket(el, meta, input, r) {
  const m = meta.market || {};
  if (m.district_trend && r.region) districtTrendCard(el, meta, r);
  if (!m.nearby_sales) return;
  const card = h("section", { class: "th-card", "data-variable": "" }, h("h2", { class: "th-card__title" }, t("market.recent")), skeleton());
  el.append(card);
  const fmtDate = (s) => new Intl.DateTimeFormat(lang() === "ar" ? "ar-SA-u-nu-latn-ca-gregory" : "en-US", { year: "numeric", month: "short" }).format(new Date(s));
  try {
    const d = await request(`${m.nearby_sales}?lat=${input.lat}&lon=${input.lon}&limit=6`);
    card.lastChild.replaceWith(h("div", { class: "th-sales" }, (d.nearby || []).slice(0, 6).map((s) => h("div", { class: "th-sale" },
      h("span", { class: "th-sale__addr" }, h("bdi", {}, s.address)), h("span", { class: "th-sale__price" }, moneyNode(s.sale_price, meta.currency, lang())),
      h("span", { class: "th-sale__meta" }, fmtDate(s.sale_date), " · ", formatValue("dist_park_m", s.distance_m, { lang: lang() }), " · ", s.bldgclass)))));
  } catch (_) { card.remove(); }
  if (m.comps) trendCard(el, meta, input);
}

/* Riyadh: yearly median deed price per m² in the predicted district (one source, see riyadh_market.py) */
async function districtTrendCard(el, meta, r) {
  try {
    const d = await request(`${meta.market.district_trend}?district=${encodeURIComponent(r.region)}`);
    if (!d.available || d.years.length < 3) return;
    const L = lang(), n = d.years.length, money = (v) => moneyText(v, meta.currency, L);   // plain text: the SVG riyal sign cannot live in a string
    const year = (i) => (i === n - 1 && d.last_year_partial && d.years[i] === d.last_year ? t("market.partialYear", { year: d.years[i] }) : String(d.years[i]));
    const first = d.median_psqm[0], last = d.median_psqm[n - 1], pct = Math.round((last / first - 1) * 100);
    const iso = (x) => `\u2066${x}\u2069`;   // LTR-isolate numbers/ranges inside Arabic sentences
    const vars = { area: d.district, range: iso(`${year(0)}–${year(n - 1)}`), from: iso(money(first)), to: iso(money(last)),
      unit: unitLabel(meta.area_unit, L), change: iso(`${pct > 0 ? "+" : ""}${num(pct, L)}%`) };
    el.prepend(h("section", { class: "th-card", "data-variable": "" },
      h("h2", { class: "th-card__title" }, t("market.trendIn", { area: d.district })),
      sparkline(d.median_psqm),
      h("div", { class: "th-trend__labels", dir: "ltr" }, h("bdi", {}, year(0)), h("bdi", {}, year(n - 1))),
      h("p", { class: "th-visually-hidden" }, t("market.districtTrendAria", vars)),
      h("p", { class: "th-card__subtitle", "aria-hidden": "true" }, t("market.districtTrendNote", vars)),
      h("p", { class: "th-card__subtitle" }, t("market.districtTrendSource"))));
  } catch (_) { /* optional card */ }
}

async function trendCard(el, meta, input) {
  try {
    const c = await request(`${meta.market.comps}?lat=${input.lat}&lon=${input.lon}`);
    if (!c.available || !c.trend || c.trend.length < 3) return;
    el.append(h("section", { class: "th-card", "data-variable": "" }, h("h2", { class: "th-card__title" }, t("market.trendIn", { area: c.summary.zip_code })),
      sparkline(c.trend.map((p) => p.median)),
      h("div", { class: "th-trend__labels", dir: "ltr" }, h("bdi", {}, c.trend[0].month), h("bdi", {}, c.trend[c.trend.length - 1].month)),
      h("p", { class: "th-card__subtitle" }, t("market.medianSource", { value: moneyNode(c.summary.median_price, meta.currency, lang()).textContent, source: c.summary.source }))));
  } catch (_) { /* optional card */ }
}
