// Nearby / location features panel (spec v2 §3).
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t } from "./i18n.js";

const ORDER = ["transport", "education", "amenities", "safety", "projects"];

/** rows: [{ group, feature, label, icon, value }] — groups with no rows are omitted. */
export function nearby(rows, { onPick } = {}) {
  const groups = ORDER.map((g) => [g, rows.filter((r) => r.group === g)]).filter(([, rs]) => rs.length);
  return h("section", { class: "th-card th-nearby" },
    h("h2", { class: "th-card__title" }, t("nearby.title")),
    groups.map(([g, rs]) => h("div", { class: "th-nearby__group" },
      h("h3", { class: "th-nearby__heading" }, t(`nearby.groups.${g}`)),
      rs.map((r) => h("button", { type: "button", class: "th-nearby__row", dataset: { feature: r.feature }, onclick: () => onPick?.(r) },
        h("span", { class: "th-nearby__icon" }, icon(r.icon || "map-pin", { size: 16 })),
        h("span", { class: "th-nearby__label" }, r.label),
        h("span", { class: "th-nearby__value", "data-variable": "" }, h("bdi", {}, r.value)))))));
}
