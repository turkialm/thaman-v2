/* THAMAN shared UI components (spec §4). One implementation for both cities.
   Depends on: shared/icons.js (THIcons), shared/brand/logo.js (THBrand), shared/i18n.js (THI18n).
   Every renderer returns an HTML string or wires an existing element; no city logic lives here. */
(function (g) {
  "use strict";
  const icon = (n, o) => g.THIcons.icon(n, o);
  const t = (k, v) => g.THI18n.t(k, v);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const reducedMotion = () => g.matchMedia && g.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ── Formatting (§5: Intl, Western digits in both languages) ──────────── */
  const locale = () => (g.THI18n.lang === "ar" ? "ar-SA-u-nu-latn" : "en-US");
  function money(v, currency, { signed = false } = {}) {
    if (v == null || !isFinite(v)) return "—";
    const f = new Intl.NumberFormat(locale(), { style: "currency", currency, maximumFractionDigits: 0 });
    const s = f.format(Math.abs(Math.round(v)));
    return signed ? (v >= 0 ? "+" : "−") + s : (v < 0 ? "−" : "") + s;
  }
  /* Price split into number + currency code, placed per locale (§4.5) */
  function moneyParts(v, currency, label) {
    const parts = new Intl.NumberFormat(locale(), { style: "currency", currency, currencyDisplay: "code",
      maximumFractionDigits: 0 }).formatToParts(Math.round(v));
    const num = parts.filter((p) => p.type !== "currency" && p.type !== "literal").map((p) => p.value).join("");
    const curFirst = parts.findIndex((p) => p.type === "currency") < parts.findIndex((p) => p.type === "integer");
    return { num, cur: label || currency, curFirst: curFirst && g.THI18n.lang !== "ar" };
  }
  const number = (v, d = 0) => (v == null || !isFinite(v)) ? "—" :
    new Intl.NumberFormat(locale(), { maximumFractionDigits: d }).format(v);

  /* ── Count-up for the predicted price (600ms) ─────────────────────────── */
  function countUp(el, to, fmt, ms = 600) {
    if (reducedMotion()) { el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (now) => {
      const p = Math.min(1, (now - t0) / ms);
      const e = 1 - Math.pow(1 - p, 3);
      el.textContent = fmt(to * e);
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* ── Result card (§4.5) ───────────────────────────────────────────────
     r = { prediction, low, high, confidence: "high"|"medium"|"low", currency,
           area, area_unit, price_per_unit, medape } */
  function resultCard(r) {
    const span = Math.max(r.high - r.low, 1);
    const pad = span * 0.25;                     // track extends 25% beyond the interval each side
    const lo = r.low - pad, hi = r.high + pad;
    const pct = (v) => (((v - lo) / (hi - lo)) * 100).toFixed(1) + "%";
    const p = moneyParts(r.prediction, r.currency, r.currency_label);
    const unit = r.area_unit_label || r.area_unit;
    const symbol = !/\p{L}/u.test(p.cur);   // "$" sits tight; codes like "SAR" get a gap
    const cur = `<span class="th-result__currency${symbol ? " th-result__currency--symbol" : ""}">${esc(p.cur)}</span>`;
    return `
<section class="th-card th-result" aria-live="polite" aria-labelledby="th-result-ov">
  <p class="th-result__overline" id="th-result-ov">${esc(t("result.overline"))}</p>
  <p class="th-result__price"><bdi>${p.curFirst ? cur : ""}<span class="th-num" data-countup="${Math.round(r.prediction)}">${esc(p.num)}</span>${p.curFirst ? "" : cur}</bdi></p>
  <div class="th-range" role="img" aria-label="${esc(t("result.rangeAria", { low: money(r.low, r.currency), high: money(r.high, r.currency) }))}"
       style="--th-range-lo:${pct(r.low)};--th-range-hi:${pct(r.high)};--th-range-pt:${pct(r.prediction)}">
    <div class="th-range__track"><div class="th-range__fill"></div><div class="th-range__dot"></div></div>
    <div class="th-range__labels"><bdi>${esc(money(r.low, r.currency))}</bdi><bdi>${esc(money(r.high, r.currency))}</bdi></div>
  </div>
  <span class="th-conf th-conf--${r.confidence}">${esc(t(`result.conf.${r.confidence}`))}</span>
  <div class="th-metrics">
    <div class="th-metric"><span class="th-metric__label">${esc(t("result.pricePerUnit", { unit }))}</span>
      <span class="th-metric__value${money(r.price_per_unit, r.currency).length > 8 ? " th-metric__value--sm" : ""}"><bdi>${esc(money(r.price_per_unit, r.currency))}</bdi></span></div>
    <div class="th-metric"><span class="th-metric__label">${esc(t("result.area"))}</span>
      <span class="th-metric__value"><bdi>${esc(number(r.area))} <span class="th-metric__unit">${esc(unit)}</span></bdi></span></div>
    <div class="th-metric"><span class="th-metric__label">${esc(t("result.medape"))}</span>
      <span class="th-metric__value"><bdi>±${esc(number(r.medape, 2))}%</bdi></span></div>
  </div>
  <div class="th-result__actions">
    <button type="button" class="th-btn th-btn--secondary" data-action="report">${icon("download", { size: 16 })}<span>${esc(t("result.download"))}</span></button>
    <button type="button" class="th-btn th-btn--ghost" data-action="compare">${icon("git-compare-arrows", { size: 16 })}<span>${esc(t("result.compare"))}</span></button>
    <button type="button" class="th-btn th-btn--ghost th-btn--icon" data-action="share" aria-label="${esc(t("result.share"))}" title="${esc(t("result.share"))}">${icon("share-2")}</button>
  </div>
  ${r.note ? `<p class="th-result__note">${esc(r.note)}</p>` : ""}
</section>`;
  }
  function animateResult(root, r) {
    const el = root.querySelector("[data-countup]");
    if (!el) return;
    countUp(el, r.prediction, (v) => moneyParts(v, r.currency, r.currency_label).num);
  }

  /* ── SHAP chart (§4.6) ────────────────────────────────────────────────
     items = [{ feature, value, contribution }], base = base value,
     describe(feature) → { label, icon, valueText, sentence(contribText) } */
  function shapChart({ items, base, prediction, currency, describe, top = 8 }) {
    const sorted = [...items].sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    const shown = sorted.slice(0, top), rest = sorted.slice(top);
    const max = Math.max(...shown.map((s) => Math.abs(s.contribution)), 1);
    const rows = shown.map((s, i) => {
      const d = describe(s.feature, s.value);
      const pos = s.contribution >= 0;
      // bar fills at most 60% of its half so the value label always fits beyond it
      const w = ((Math.abs(s.contribution) / max) * 60).toFixed(1);
      const c = money(s.contribution, currency, { signed: true });
      const sentence = d.sentence ? d.sentence(c) : t("shap.sentence", { label: d.label, value: c });
      // contribution label sits just past the bar end, inside the half it grows into
      const lblPos = pos ? `inset-inline-start:calc(50% + ${(w / 2).toFixed(2)}% + 6px)` :
                           `inset-inline-end:calc(50% + ${(w / 2).toFixed(2)}% + 6px)`;
      return `
    <div class="th-shap__row" tabindex="0" style="--th-i:${i}" aria-label="${esc(sentence)}">
      <span class="th-shap__label">${icon(d.icon || "info", { size: 16 })}<span class="th-shap__label-text">${esc(d.label)}</span>
        ${d.valueText ? `<span class="th-shap__value"><bdi>${esc(d.valueText)}</bdi></span>` : ""}</span>
      <span class="th-shap__bar">
        <span class="th-shap__fill th-shap__fill--neg" data-w="${pos ? 0 : w}"></span>
        <span class="th-shap__fill th-shap__fill--pos" data-w="${pos ? w : 0}"></span>
        <span class="th-shap__contrib th-shap__contrib--${pos ? "pos" : "neg"}" style="${lblPos}"><bdi>${esc(c)}</bdi></span>
      </span>
      <span class="th-shap__tip">${esc(sentence)}</span>
    </div>`;
    }).join("");
    const restSum = rest.reduce((a, s) => a + s.contribution, 0);
    const table = sorted.map((s) => `<tr><td>${esc(describe(s.feature, s.value).label)}</td><td>${esc(money(s.contribution, currency, { signed: true }))}</td></tr>`).join("");
    return `
<section class="th-card th-shap">
  <h2 class="th-card__title">${esc(t("shap.title"))}</h2>
  <p class="th-shap__summary"><span>${esc(t("shap.base"))} <strong><bdi>${esc(money(base, currency))}</bdi></strong></span>
    ${icon("chevron-right", { size: 16, dir: true })}
    <span>${esc(t("shap.yours"))} <strong><bdi>${esc(money(prediction, currency))}</bdi></strong></span></p>
  <div class="th-shap__rows">${rows}</div>
  ${rest.length ? `<p class="th-shap__more">${esc(t("shap.more", { n: rest.length, value: money(restSum, currency, { signed: true }) }))}</p>` : ""}
  <table class="th-visually-hidden"><caption>${esc(t("shap.title"))}</caption>
    <thead><tr><th>${esc(t("shap.factor"))}</th><th>${esc(t("shap.effect"))}</th></tr></thead><tbody>${table}</tbody></table>
</section>`;
  }
  /* Grow bars from the zero axis, staggered 30ms (set after insertion) */
  function animateShap(root) {
    const fills = root.querySelectorAll(".th-shap__fill");
    const apply = () => fills.forEach((f) => { f.style.inlineSize = (f.dataset.w || 0) + "%"; });
    if (reducedMotion()) apply(); else requestAnimationFrame(() => requestAnimationFrame(apply));
  }

  /* ── Nearby features (§4.7) ───────────────────────────────────────────
     groups = [{ id, title, rows: [{ key, label, icon, value }] }] */
  function nearby(groups, title) {
    const body = groups.filter((gr) => gr.rows.length).map((gr) => `
  <div class="th-nearby__group">
    <h3 class="th-nearby__heading">${esc(gr.title)}</h3>
    ${gr.rows.map((r) => `
    <button type="button" class="th-nearby__row" data-feature="${esc(r.key)}">
      <span class="th-nearby__icon">${icon(r.icon || "map-pin", { size: 16 })}</span>
      <span class="th-nearby__label">${esc(r.label)}</span>
      <span class="th-nearby__value"><bdi>${esc(r.value)}</bdi></span>
    </button>`).join("")}
  </div>`).join("");
    return `<section class="th-card th-nearby"><h2 class="th-card__title">${esc(title || t("nearby.title"))}</h2>${body}</section>`;
  }

  /* ── Feedback (§4.9) ──────────────────────────────────────────────────── */
  function emptyState(examples = []) {
    return `
<section class="th-card th-empty">
  <span class="th-empty__icon">${icon("map-pin", { size: 24 })}</span>
  <h2 class="th-empty__title">${esc(t("empty.title"))}</h2>
  <p class="th-empty__hint">${esc(t("empty.hint"))}</p>
  ${examples.length ? `<div class="th-chips">${examples.map((e, i) =>
      `<button type="button" class="th-chip" data-example="${i}">${icon("map-pin", { size: 16 })}<span>${esc(e.label)}</span></button>`).join("")}</div>` : ""}
</section>`;
  }
  function errorBanner(msg, { retry = true } = {}) {
    return `<div class="th-banner" role="alert">${icon("circle-alert")}<span class="th-banner__msg">${esc(msg)}</span>
      ${retry ? `<button type="button" class="th-btn th-btn--ghost th-btn--sm" data-action="retry">${esc(t("error.retry"))}</button>` : ""}</div>`;
  }
  function resultSkeleton() {
    return `<section class="th-card th-stack" aria-busy="true" aria-label="${esc(t("loading"))}">
      <span class="th-skeleton th-skel-line th-skel-line--md"></span>
      <span class="th-skeleton th-skel-line th-skel-line--lg"></span>
      <span class="th-skeleton th-skel-line"></span>
      <div class="th-skel-tiles"><span class="th-skeleton"></span><span class="th-skeleton"></span><span class="th-skeleton"></span></div>
    </section>`;
  }
  function formSkeleton() {
    return `<section class="th-card th-stack" aria-busy="true">
      ${'<span class="th-skeleton th-skel-line th-skel-line--md"></span><span class="th-skeleton" style="block-size:44px"></span>'.repeat(3)}
      <span class="th-skeleton" style="block-size:48px"></span></section>`;
  }

  /* Toasts: bottom centre, auto-dismiss 4s */
  function toast(msg, { kind = "info", ms = 4000 } = {}) {
    let host = document.querySelector(".th-toasts");
    if (!host) {
      host = document.createElement("div");
      host.className = "th-toasts";
      host.setAttribute("role", "status");
      host.setAttribute("aria-live", "polite");
      document.body.appendChild(host);
    }
    const el = document.createElement("div");
    el.className = `th-toast th-toast--${kind}`;
    el.innerHTML = `${icon(kind === "warning" ? "triangle-alert" : "info")}<span>${esc(msg)}</span>`;
    host.appendChild(el);
    setTimeout(() => { el.dataset.leaving = ""; setTimeout(() => el.remove(), 220); }, ms);
  }

  /* ── Segmented control (city switcher) ────────────────────────────────── */
  function segmented(el, { onChange } = {}) {
    const btns = [...el.querySelectorAll("button")];
    el.style.setProperty("--th-seg-count", btns.length);
    const select = (i, fire) => {
      btns.forEach((b, j) => { b.setAttribute("aria-checked", String(i === j)); b.tabIndex = i === j ? 0 : -1; });
      el.style.setProperty("--th-seg-index", i);
      if (fire && onChange) onChange(btns[i].dataset.value);
    };
    btns.forEach((b, i) => {
      b.setAttribute("role", "radio");
      b.addEventListener("click", () => select(i, true));
      b.addEventListener("keydown", (e) => {
        const rtl = document.dir === "rtl";
        const next = { ArrowRight: rtl ? -1 : 1, ArrowLeft: rtl ? 1 : -1 }[e.key];
        if (next) { e.preventDefault(); const j = (i + next + btns.length) % btns.length; select(j, true); btns[j].focus(); }
      });
    });
    el.setAttribute("role", "radiogroup");
    return { select: (value, fire = false) => select(Math.max(0, btns.findIndex((b) => b.dataset.value === value)), fire) };
  }

  /* ── Search / autocomplete (§4.4): ≤6 results, arrow keys, "/" shortcut ── */
  function search(root, { fetchResults, onPick, debounce = 300 }) {
    const input = root.querySelector(".th-search__input");
    const list = root.querySelector(".th-search__results");
    let items = [], active = -1, timer = null, seq = 0;
    const hl = (text, q) => {
      const i = text.toLowerCase().indexOf(q.toLowerCase());
      return i < 0 || !q ? esc(text) : esc(text.slice(0, i)) + "<mark>" + esc(text.slice(i, i + q.length)) + "</mark>" + esc(text.slice(i + q.length));
    };
    const render = (q) => {
      list.innerHTML = items.slice(0, 6).map((r, i) => `
        <li class="th-search__result" role="option" id="th-sr-${i}" aria-selected="${i === active}">
          ${icon("map-pin")}<span><span class="th-search__primary">${hl(r.primary, q)}</span><br>
          <span class="th-search__secondary">${esc(r.secondary || "")}</span></span></li>`).join("") ||
        (q.length > 2 ? `<li class="th-search__empty">${esc(t("search.none"))}</li>` : "");
      input.setAttribute("aria-expanded", String(items.length > 0));
      input.setAttribute("aria-activedescendant", active >= 0 ? `th-sr-${active}` : "");
    };
    const pick = (i) => { const r = items[i]; if (!r) return; input.value = r.primary; items = []; render(""); onPick(r); };
    input.addEventListener("input", () => {
      root.toggleAttribute("data-filled", !!input.value);
      clearTimeout(timer);
      const q = input.value.trim();
      if (q.length < 3) { items = []; active = -1; render(q); return; }
      timer = setTimeout(async () => {
        const my = ++seq;
        const res = await fetchResults(q).catch(() => []);
        if (my !== seq) return;
        items = res.slice(0, 6); active = -1; render(q);
      }, debounce);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!items.length) return;
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
        render(input.value.trim());
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (active >= 0) pick(active);
        else if (items.length) pick(0);
      } else if (e.key === "Escape") { items = []; render(""); }
    });
    list.addEventListener("mousedown", (e) => {
      const li = e.target.closest(".th-search__result");
      if (li) { e.preventDefault(); pick(+li.id.split("-").pop()); }
    });
    root.querySelector(".th-search__clear")?.addEventListener("click", () => {
      input.value = ""; root.removeAttribute("data-filled"); items = []; render(""); input.focus();
    });
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-autocomplete", "list");
    input.setAttribute("aria-expanded", "false");
    list.setAttribute("role", "listbox");
    document.addEventListener("keydown", (e) => {
      if (e.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName)) { e.preventDefault(); input.focus(); }
    });
    input.addEventListener("blur", () => setTimeout(() => { items = []; render(""); }, 150));
  }

  /* ── Modal (native <dialog>: focus trap + Esc built in) ───────────────── */
  function modal({ title, body, actions = "" }) {
    const d = document.createElement("dialog");
    d.className = "th-modal";
    d.setAttribute("aria-labelledby", "th-modal-title");
    d.innerHTML = `<div class="th-modal__head"><h2 class="th-modal__title" id="th-modal-title">${esc(title)}</h2>
      <button type="button" class="th-btn th-btn--ghost th-btn--icon" data-close aria-label="${esc(t("close"))}">${icon("x")}</button></div>
      <div class="th-modal__body">${body}</div>${actions ? `<div class="th-modal__foot">${actions}</div>` : ""}`;
    d.addEventListener("click", (e) => { if (e.target === d || e.target.closest("[data-close]")) d.close(); });
    d.addEventListener("close", () => d.remove());
    document.body.appendChild(d);
    d.showModal();
    return d;
  }

  /* ── Bottom sheet (mobile): peek 120px / half / full, drag + tap ───────── */
  function bottomSheet(panel) {
    const handle = panel.querySelector(".th-sheet-handle");
    if (!handle) return { set() {} };
    const states = ["peek", "half", "full"];
    const set = (s) => { panel.dataset.sheet = s; handle.setAttribute("aria-label", g.THI18n.t(`sheet.${s}`)); };
    set(panel.dataset.sheet || "peek");
    let y0 = null;
    handle.addEventListener("click", () => set(states[(states.indexOf(panel.dataset.sheet) + 1) % 3]));
    handle.addEventListener("pointerdown", (e) => { y0 = e.clientY; handle.setPointerCapture(e.pointerId); });
    handle.addEventListener("pointerup", (e) => {
      if (y0 == null) return;
      const dy = e.clientY - y0; y0 = null;
      if (Math.abs(dy) < 24) return;
      const i = states.indexOf(panel.dataset.sheet);
      set(states[Math.max(0, Math.min(2, i + (dy < 0 ? 1 : -1)))]);
    });
    return { set };
  }

  /* ── Theme (light/dark), persisted per viewer ─────────────────────────── */
  function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem("th-theme"); } catch (_) {}
    const sys = g.matchMedia && g.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    setTheme(saved || sys, false);
  }
  function setTheme(theme, persist = true) {
    document.documentElement.dataset.theme = theme;
    if (persist) { try { localStorage.setItem("th-theme", theme); } catch (_) {} }
    document.dispatchEvent(new CustomEvent("th:theme", { detail: theme }));
  }

  g.THUI = {
    esc, money, moneyParts, number, countUp,
    resultCard, animateResult, shapChart, animateShap, nearby,
    emptyState, errorBanner, resultSkeleton, formSkeleton, toast,
    segmented, search, modal, bottomSheet, initTheme, setTheme,
  };
})(window);
