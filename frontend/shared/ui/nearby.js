// Nearby / location features panel (spec v2 §3).
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t } from "./i18n.js";

const ORDER = ["transport", "education", "amenities", "safety", "projects"];

/** rows: [{ group, feature, label, icon, value }] — groups with no rows are omitted.
 * Progressive disclosure (Phase 3): the first TOP rows show; the rest sit behind "Show all". */
const TOP = 3;
const row = (r, onPick) => h("button", { type: "button", class: "th-nearby__row", dataset: { feature: r.feature }, onclick: () => onPick?.(r) },
  h("span", { class: "th-nearby__icon" }, icon(r.icon || "map-pin", { size: 16 })),
  h("span", { class: "th-nearby__label" }, r.label),
  h("span", { class: "th-nearby__value", "data-variable": "" }, h("bdi", {}, r.value)));

export function nearby(rows, { onPick } = {}) {
  const ordered = ORDER.flatMap((g) => rows.filter((r) => r.group === g));
  const top = ordered.slice(0, TOP), rest = ordered.slice(TOP);
  const groups = ORDER.map((g) => [g, rest.filter((r) => r.group === g)]).filter(([, rs]) => rs.length);
  return h("section", { class: "th-card th-nearby" },
    h("h2", { class: "th-card__title" }, t("nearby.title")),
    h("div", { class: "th-nearby__group" }, top.map((r) => row(r, onPick))),
    rest.length > 0 && h("details", { class: "th-disclosure" },
      h("summary", {}, icon("chevron-down", { size: 16 }), h("span", {}, t("nearby.showAll", { n: ordered.length }))),
      h("div", { class: "th-disclosure__body" },
        groups.map(([g, rs]) => h("div", { class: "th-nearby__group" },
          h("h3", { class: "th-nearby__heading" }, t(`nearby.groups.${g}`)),
          rs.map((r) => row(r, onPick)))))));
}
