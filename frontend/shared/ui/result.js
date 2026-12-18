// Valuation result card (spec v2 §3) + traps 3, 4 and 8.
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t, current as lang } from "./i18n.js";
import { moneyNode, num, unitLabel, money } from "./format.js";
import { button } from "./controls.js";

/** Trap 3: confidence from relative interval width w = (high − low) / prediction. */
export function confidence(r) {
  // label_width: server-chosen width for the label (Riyadh: type-level, plots by tier; L-28), else the range's own
  const w = r.label_width ?? (r.high - r.low) / Math.max(r.prediction, 1);
  // Calibrated 80% range [ŷe^-q, ŷe^q] has relative width 2·sinh(q): q < 0.3 (±35%) high, q < 0.5 medium.
  if ((r.warnings || []).length) return "low";   // real limits only; notes (how it was priced) don't count
  if (r.interval_level) return w < 0.61 ? "high" : w < 1.05 ? "medium" : "low";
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
      // clamp at 0: the first frame's timestamp can be earlier than t0, which made e negative (seen live: −9,604,785 flashed before 2,304,000)
      const p = Math.max(0, Math.min(1, (now - t0) / 600)), e = 1 - (1 - p) ** 3;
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
    "aria-label": t("result.rangeAria", { low: money(r.low, r.currency, lang()), high: money(r.high, r.currency, lang()) }) },
    h("div", { class: "th-range__track" }, h("div", { class: "th-range__fill" }), h("div", { class: "th-range__dot" })),
    h("div", { class: "th-range__labels" }, moneyNode(r.low, r.currency, lang()), moneyNode(r.high, r.currency, lang())));
  bar.style.cssText = `--th-range-lo:${pct(r.low)};--th-range-hi:${pct(r.high)};--th-range-pt:${pct(r.prediction)}`;
  if (!r.interval_level) return bar;
  // calibrated range (conformal): say what it means
  return h("div", {}, bar, h("p", { class: "th-range__caption" }, t("result.rangeLevel", { pct: Math.round(r.interval_level * 100) })));
}

function metric(label, value, mod = "") {   // mod "text": a word, not a number; it wraps instead of being cut
  return h("div", { class: "th-metric" }, h("span", { class: "th-metric__label", "data-variable": "" }, label),
    h("span", { class: `th-metric__value${mod ? ` th-metric__value--${mod}` : ""}`, "data-variable": "" }, value));
}

/** r = normalized prediction (see shared/api.js). actions = { onCompare, onShare, onFeedback } */
export function resultCard(r, actions = {}) {
  const L = lang(), conf = confidence(r), price = priceBlock(r);
  const card = h("section", { class: "th-card th-result", "aria-labelledby": "th-result-ov" },
    h("p", { class: "th-result__overline", id: "th-result-ov" }, t("result.overline")),
    price.node, rangeBar(r),
    ...(r.warnings || []).map((w) => h("p", { class: "th-result__warn", role: "note" }, t(`result.warn.${w}`, r.warning_vars || {}))),
    ...(r.notes || []).map((w) => h("p", { class: "th-result__info", role: "note" }, t(`result.warn.${w}`, r.warning_vars || {}))),
    h("span", { class: `th-conf th-conf--${conf}`, "data-variable": "" }, t(`result.conf.${conf}`)),
    h("div", { class: "th-metrics" },
      ...(r.price_per_unit == null ? [] : [   // apartment comparables don't use the entered area
        metric(t("result.pricePerUnit", { unit: unitLabel(r.area_unit, L) }), moneyNode(r.price_per_unit, r.currency, L)),
        metric(t("result.area"), h("bdi", {}, num(r.area, L), " ", h("span", { class: "th-metric__unit" }, unitLabel(r.area_unit, L))))]),
      metric(t("result.medape"), r.medape == null
        ? h("span", { class: "th-metric__why", title: t("result.medapeNoneWhy"), tabindex: "0", "aria-describedby": "th-medape-why" },
            t("result.medapeNone"), "\u00a0", icon("info", { size: 16 }))   // villas: no 2026 holdout deals; the note below says why
        : h("bdi", {}, `±${num(r.medape, L, 2)}%`), r.medape == null ? "text" : "")),
    h("div", { class: "th-result__actions" },
      button(t("result.compare"), { variant: "ghost", icon: "git-compare-arrows", onclick: actions.onCompare }),
      h("button", { type: "button", class: "th-btn th-btn--ghost th-btn--icon", "aria-label": t("result.share"), title: t("result.share"), onclick: actions.onShare }, icon("share-2")),
      actions.onFeedback && button(t("fb.open"), { variant: "ghost", icon: "message-square", onclick: actions.onFeedback })),
    h("p", { class: "th-result__note" }, t("result.medapeNote")),
    ...(r.medape == null ? [h("p", { class: "th-result__note", id: "th-medape-why" }, t("result.medapeNoneWhy"))] : []));
  card.animate = price.run;
  return card;
}
