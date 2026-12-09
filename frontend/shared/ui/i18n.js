// Strings live only in i18n/{en,ar}.json (rule 2). <html lang dir> follows language.
const BASE = new URL("../i18n/", import.meta.url);
const cache = {};
let lang = "en";
let strings = {};

export async function load(next) {
  lang = next === "ar" ? "ar" : "en";
  cache[lang] ??= await (await fetch(new URL(`${lang}.json`, BASE))).json();
  strings = cache[lang];
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.dispatchEvent(new CustomEvent("th:lang", { detail: lang }));
  return lang;
}

export const current = () => lang;

/** True when a string exists (for optional, per-field labels). */
export const has = (key) => key.split(".").reduce((o, k) => (o && o[k] != null ? o[k] : null), strings) != null;

export function t(key, vars) {
  let s = key.split(".").reduce((o, k) => (o && o[k] != null ? o[k] : null), strings);
  if (s == null) { console.warn("i18n missing:", key); return key; }
  if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (vars[k] != null ? vars[k] : m));
  return s;
}

/** Fill static markup: data-i18n (text) and data-i18n-attr="aria-label:key;title:key". */
export function apply(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  root.querySelectorAll("[data-i18n-attr]").forEach((el) => {
    for (const pair of el.dataset.i18nAttr.split(";")) {
      const [attr, key] = pair.split(":").map((x) => x.trim());
      if (attr && key) el.setAttribute(attr, t(key));
    }
  });
}
