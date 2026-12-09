/* Shared top bar for secondary pages (Analytics, Batch, Embed, 404, landing).
   Usage: <header class="th-topbar" data-th-chrome data-current="analytics"></header>
   then load icons.js, brand/logo.js, i18n.js, components/components.js, this file.
   The language toggle is shown only on pages whose content is fully translated
   (data-bilingual on <body>); the others stay English rather than half-translated. */
(function (g) {
  "use strict";
  const { icon } = g.THIcons;

  async function mount() {
    const bar = document.querySelector("[data-th-chrome]");
    g.THUI.initTheme();
    const bilingual = document.body.hasAttribute("data-bilingual");
    let lang = "en";
    if (bilingual) {
      try { lang = new URLSearchParams(location.search).get("lang") || localStorage.getItem("th-lang") || "en"; } catch (_) {}
    }
    await g.THI18n.load(lang);
    if (!bar) return;
    const cur = bar.dataset.current || "";
    const link = (id, href, ic, key, ext) =>
      `<a class="th-btn th-btn--ghost th-btn--sm" href="${href}"${ext ? ' target="_blank" rel="noopener"' : ""}${cur === id ? ' aria-current="page"' : ""}>${icon(ic, { size: 16 })}<span class="th-btn__label">${g.THI18n.t(key)}</span></a>`;
    const render = () => {
      const dark = document.documentElement.dataset.theme === "dark";
      bar.innerHTML = `
        <div class="th-topbar__start"><a href="/ui" class="th-topbar__brand" aria-label="THAMAN">${g.THBrand.logo({ variant: "full", mono: true, size: 28 })}</a></div>
        <div class="th-topbar__center"></div>
        <div class="th-topbar__end">
          <nav class="th-topbar__nav th-topbar__nav--always" aria-label="Pages">
            ${link("app", "/ui", "map-pin", "nav.app")}
            ${link("analytics", "/ui/charts.html", "bar-chart-3", "nav.analytics")}
            ${link("batch", "/ui/batch.html", "layers-2", "nav.batch")}
            ${link("api", "/docs", "external-link", "nav.api", true)}
          </nav>
          ${bilingual ? `<div class="th-lang" role="group" aria-label="${g.THI18n.t("lang.label")}">
            <button type="button" data-lang="en" lang="en" aria-pressed="${g.THI18n.lang === "en"}">EN</button>
            <button type="button" data-lang="ar" lang="ar" aria-pressed="${g.THI18n.lang === "ar"}">ع</button></div>` : ""}
          <button type="button" class="th-btn th-btn--ghost th-btn--icon" data-theme-toggle
            aria-label="${g.THI18n.t(dark ? "theme.toLight" : "theme.toDark")}">${icon(dark ? "sun" : "moon")}</button>
        </div>`;
      bar.querySelector("[data-theme-toggle]").addEventListener("click", () =>
        g.THUI.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
      bar.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", async () => {
        try { localStorage.setItem("th-lang", b.dataset.lang); } catch (_) {}
        await g.THI18n.load(b.dataset.lang);
        render();
      }));
    };
    render();
    document.addEventListener("th:theme", render);
  }

  g.THChrome = { ready: mount() };
})(window);
