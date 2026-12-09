// Top bar (spec v2 §3): logo · city switcher · language, theme, About.
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t, current as lang } from "./i18n.js";
import { logo } from "./logo.js";
import { segmented } from "./controls.js";

/** cities: [{ id, switchLabel }]; links: [{ href, icon, key, current?, external? }] */
export function topbar({ cities = [], city, onCity, onLang, onTheme, links = [] } = {}) {
  const dark = document.documentElement.dataset.theme === "dark";
  const brand = h("a", { href: "/", class: "th-topbar__brand", "aria-label": "THAMAN" },
    logo({ variant: "full", mono: true, size: 28 }), logo({ variant: "compact", mono: true, size: 24 }));
  const sw = cities.length > 1 && segmented(cities.map((c) => ({ value: c.id, label: c.switchLabel })),
    { value: city, onChange: onCity, label: t("city.switcher") });
  const langBtn = (code, text) => h("button", { type: "button", lang: code, "aria-pressed": String(lang() === code), onclick: () => onLang?.(code) }, text);
  return h("header", { class: "th-topbar" },
    h("div", { class: "th-topbar__start" }, brand),
    h("div", { class: "th-topbar__center", "data-variable": "" }, sw || null),   // selected city differs
    h("div", { class: "th-topbar__end" },
      h("nav", { class: "th-topbar__nav", "aria-label": t("nav.pages") }, links.map((l) =>
        h("a", { class: "th-btn th-btn--ghost th-btn--sm", href: l.href, "aria-current": l.current ? "page" : null,
          target: l.external ? "_blank" : null, rel: l.external ? "noopener" : null },
          icon(l.icon, { size: 16 }), h("span", { class: "th-btn__label" }, t(l.key))))),
      h("div", { class: "th-lang", role: "group", "aria-label": t("lang.label") }, langBtn("en", "EN"), langBtn("ar", "ع")),
      h("button", { type: "button", class: "th-btn th-btn--ghost th-btn--icon", "aria-label": t(dark ? "theme.toLight" : "theme.toDark"),
        title: t(dark ? "theme.toLight" : "theme.toDark"), onclick: onTheme }, icon(dark ? "sun" : "moon"))));
}

/** Theme: prefers-color-scheme by default, user choice in localStorage. */
export function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("th-theme"); } catch (_) {}
  setTheme(saved || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"), false);
}
export function setTheme(theme, persist = true) {
  document.documentElement.dataset.theme = theme;
  if (persist) { try { localStorage.setItem("th-theme", theme); } catch (_) {} }
  document.dispatchEvent(new CustomEvent("th:theme", { detail: theme }));
}
