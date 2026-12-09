/* THAMAN i18n (spec §5): strings live in shared/i18n/{en,ar}.json — zero hard-coded UI text.
   await THI18n.load("ar"); THI18n.t("result.overline"); THI18n.t("shap.more", { n: 3 })
   Sets <html lang dir> from the LANGUAGE (never from the city). */
(function (g) {
  "use strict";
  const BASE = (document.currentScript && document.currentScript.src.replace(/i18n\.js.*$/, "i18n/")) || "/ui/shared/i18n/";
  const cache = {};
  const api = {
    lang: "en",
    strings: {},
    async load(lang) {
      lang = lang === "ar" ? "ar" : "en";
      if (!cache[lang]) {
        const r = await fetch(BASE + lang + ".json", { cache: "no-cache" });
        cache[lang] = await r.json();
      }
      api.lang = lang;
      api.strings = cache[lang];
      document.documentElement.lang = lang;
      document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
      api.apply(document);
      document.dispatchEvent(new CustomEvent("th:lang", { detail: lang }));
      return api;
    },
    t(key, vars) {
      let s = key.split(".").reduce((o, k) => (o && o[k] != null ? o[k] : null), api.strings);
      if (s == null) { console.warn("THI18n: missing", key); return key; }
      if (vars) s = s.replace(/\{(\w+)\}/g, (m, k) => (vars[k] != null ? vars[k] : m));
      return s;
    },
    /* Fill static markup: data-i18n (text), data-i18n-attr="placeholder:key;aria-label:key" */
    apply(root) {
      root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = api.t(el.dataset.i18n); });
      root.querySelectorAll("[data-i18n-attr]").forEach((el) => {
        el.dataset.i18nAttr.split(";").forEach((pair) => {
          const [attr, key] = pair.split(":").map((s) => s.trim());
          if (attr && key) el.setAttribute(attr, api.t(key));
        });
      });
    },
  };
  g.THI18n = api;
})(window);
