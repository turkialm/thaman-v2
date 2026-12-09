// "Why this price?" (spec v2 §3 + traps 1, 2). Plain HTML/CSS diverging bars.
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t, current as lang } from "./i18n.js";
import { moneyNode, pct } from "./format.js";

/** Trap 1: log-target contributions are shown as % (expm1), raw-target as money. */
export function effectText(c, r) {
  if (r.target !== "log") return moneyNode(c, r.currency, lang(), { signed: true }).textContent;
  const p = Math.expm1(c);
  // pct() rounds to whole percent; keep tiny effects honest instead of "0%"
  return Math.abs(p) < 0.005 ? `${p < 0 ? "−" : "+"}${t("shap.underOne")}` : pct(p, lang());
}
const effectSize = (c, r) => (r.target === "log" ? Math.abs(Math.expm1(c)) : Math.abs(c));

function row(s, r, i, max, describe) {
  const d = describe(s.feature, s.value), pos = s.contribution >= 0;
  const w = ((effectSize(s.contribution, r) / max) * 60).toFixed(1);   // ≤ 60% of a half: label always fits
  const txt = effectText(s.contribution, r);
  const sentence = t("shap.sentence", { label: d.valueText ? `${d.label} (${d.valueText})` : d.label, value: txt });
  const fill = (side) => h("span", { class: `th-shap__fill th-shap__fill--${side}`, dataset: { w: side === (pos ? "pos" : "neg") ? w : 0 } });
  const label = h("span", { class: `th-shap__contrib th-shap__contrib--${pos ? "pos" : "neg"}` }, h("bdi", {}, txt));
  label.style.setProperty(pos ? "inset-inline-start" : "inset-inline-end", `calc(50% + ${(w / 2).toFixed(2)}% + 6px)`);
  const el = h("div", { class: "th-shap__row", tabindex: 0, "aria-label": sentence },
    h("span", { class: "th-shap__label" }, h("span", { "data-variable": "" }, icon(d.icon || "info", { size: 16 })), h("span", { class: "th-shap__label-text", "data-variable": "" }, d.label),
      d.valueText && h("span", { class: "th-shap__value", "data-variable": "" }, h("bdi", {}, d.valueText))),
    h("span", { class: "th-shap__bar", "data-variable": "" }, fill("neg"), fill("pos"), label),
    h("span", { class: "th-shap__tip", role: "tooltip" }, sentence));
  el.style.setProperty("--th-i", i);
  return el;
}

/** r: normalized prediction with r.shap = [{feature, value, contribution}], r.base_value, r.target. */
export function shapChart(r, describe, { top = 8 } = {}) {
  const sorted = [...r.shap].sort((a, b) => effectSize(b.contribution, r) - effectSize(a.contribution, r));
  const shown = sorted.slice(0, top), rest = sorted.slice(top);
  const max = Math.max(...shown.map((s) => effectSize(s.contribution, r)), 1e-9);
  const more = rest.length && h("details", { class: "th-shap__more" },
    h("summary", {}, h("span", { "data-variable": "" }, t("shap.more", { n: rest.length }))),   // count = data
    h("div", { class: "th-shap__rows" }, rest.map((s, i) => row(s, r, i, max, describe))));
  const card = h("section", { class: "th-card th-shap" },
    h("h2", { class: "th-card__title" }, t("shap.title"),
      h("span", { class: "th-shap__info", tabindex: 0, title: t("shap.scope"), "aria-label": t("shap.scope") }, icon("info", { size: 16 }))),
    h("p", { class: "th-shap__summary", "data-variable": "" },
      h("span", {}, t("shap.base"), " ", h("strong", {}, moneyNode(r.base_value, r.currency, lang()))),
      icon("chevron-right", { size: 16, dir: true }),
      h("span", {}, t("shap.yours"), " ", h("strong", {}, moneyNode(r.prediction, r.currency, lang())))),
    h("div", { class: "th-shap__rows" }, shown.map((s, i) => row(s, r, i, max, describe))),
    more);
  card.animate = () => {
    const apply = () => card.querySelectorAll(".th-shap__fill").forEach((f) => { f.style.inlineSize = `${f.dataset.w}%`; });
    matchMedia("(prefers-reduced-motion: reduce)").matches ? apply() : requestAnimationFrame(() => requestAnimationFrame(apply));
  };
  return card;
}
