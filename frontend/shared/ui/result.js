// Valuation result card (spec v2 §3) + traps 3, 4 and 8.
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t, current as lang } from "./i18n.js";
import { moneyNode, num, unitLabel } from "./format.js";
import { button } from "./controls.js";

/** Trap 3: confidence from relative interval width w = (high − low) / prediction. */
export function confidence(r) {
  const w = (r.high - r.low) / Math.max(r.prediction, 1);
  return w < 0.25 ? "high" : w < 0.5 ? "medium" : "low";
}

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Trap 4: animated digits are aria-hidden; the live node gets the final value once. */
function priceBlock(r) {
  const visual = h("span", { class: "th-result__price-visual", "aria-hidden": "true" }, moneyNode(0, r.currency, lang()));
  const live = h("span", { class: "th-visually-hidden", "aria-live": "polite", "aria-atomic": "true" });
  const run = () => {
    const done = () => {
      visual.replaceChildren(moneyNode(r.prediction, r.currency, lang()));
      live.textContent = `${t("result.overline")}: ${moneyNode(r.prediction, r.currency, lang()).textContent} ${r.currency}`;
    };
    if (reduced()) return done();
    const t0 = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - t0) / 600), e = 1 - (1 - p) ** 3;
      visual.replaceChildren(moneyNode(r.prediction * e, r.currency, lang()));
      p < 1 ? requestAnimationFrame(step) : done();
    };
    requestAnimationFrame(step);
  };
  return { node: h("p", { class: "th-result__price", "data-variable": "" }, visual, live), run };
}

function rangeBar(r) {
  const pad = (r.high - r.low) * 0.25, lo = r.low - pad, hi = r.high + pad;
  const pct = (v) => `${(((v - lo) / (hi - lo)) * 100).toFixed(1)}%`;
  const bar = h("div", { class: "th-range", role: "img", "data-variable": "",
    "aria-label": t("result.rangeAria", { low: moneyNode(r.low, r.currency, lang()).textContent, high: moneyNode(r.high, r.currency, lang()).textContent }) },
    h("div", { class: "th-range__track" }, h("div", { class: "th-range__fill" }), h("div", { class: "th-range__dot" })),
    h("div", { class: "th-range__labels" }, moneyNode(r.low, r.currency, lang()), moneyNode(r.high, r.currency, lang())));
  bar.style.cssText = `--th-range-lo:${pct(r.low)};--th-range-hi:${pct(r.high)};--th-range-pt:${pct(r.prediction)}`;
  return bar;
}

function metric(label, value) {
  return h("div", { class: "th-metric" }, h("span", { class: "th-metric__label", "data-variable": "" }, label),
    h("span", { class: "th-metric__value", "data-variable": "" }, value));
}

/** r = normalized prediction (see shared/api.js). actions = { onReport, onCompare, onShare } */
export function resultCard(r, actions = {}) {
  const L = lang(), conf = confidence(r), price = priceBlock(r);
  const card = h("section", { class: "th-card th-result", "aria-labelledby": "th-result-ov" },
    h("p", { class: "th-result__overline", id: "th-result-ov" }, t("result.overline")),
    price.node, rangeBar(r),
    h("span", { class: `th-conf th-conf--${conf}`, "data-variable": "" }, t(`result.conf.${conf}`)),
    h("div", { class: "th-metrics" },
      metric(t("result.pricePerUnit", { unit: unitLabel(r.area_unit, L) }), moneyNode(r.price_per_unit, r.currency, L)),
      metric(t("result.area"), h("bdi", {}, num(r.area, L), " ", h("span", { class: "th-metric__unit" }, unitLabel(r.area_unit, L)))),
      metric(t("result.medape"), h("bdi", {}, `±${num(r.medape, L, 2)}%`))),
    h("div", { class: "th-result__actions" },
      button(t("result.download"), { variant: "secondary", icon: "download", onclick: actions.onReport, attrs: { dataset: { action: "report" } } }),
      button(t("result.compare"), { variant: "ghost", icon: "git-compare-arrows", onclick: actions.onCompare }),
      h("button", { type: "button", class: "th-btn th-btn--ghost th-btn--icon", "aria-label": t("result.share"), title: t("result.share"), onclick: actions.onShare }, icon("share-2"))),
    h("p", { class: "th-result__note" }, t("result.medapeNote")));
  card.animate = price.run;
  return card;
}
