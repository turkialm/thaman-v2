// Form controls (spec v2 §3): segmented control, chips, number field, stepper.
import { h } from "./dom.js";
import { icon } from "./icons.js";

/** Segmented control (city switcher). options: [{ value, label }] */
export function segmented(options, { value, onChange, label, onLight = false } = {}) {
  const indicator = h("span", { class: "th-segmented__indicator", "aria-hidden": "true" });
  const root = h("div", { class: `th-segmented${onLight ? " th-segmented--on-light" : ""}`, role: "radiogroup", "aria-label": label }, indicator);
  root.style.setProperty("--th-seg-count", options.length);
  const btns = options.map((o) => h("button", { type: "button", role: "radio", dataset: { value: o.value } }, o.label));
  root.append(...btns);
  const select = (i, fire) => {
    btns.forEach((b, j) => { b.setAttribute("aria-checked", String(i === j)); b.tabIndex = i === j ? 0 : -1; });
    root.style.setProperty("--th-seg-index", i);
    if (fire) onChange?.(options[i].value);
  };
  btns.forEach((b, i) => {
    b.addEventListener("click", () => select(i, true));
    b.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      const j = (i + (document.dir === "rtl" ? -step : step) + btns.length) % btns.length;
      select(j, true); btns[j].focus();
    });
  });
  select(Math.max(0, options.findIndex((o) => o.value === value)), false);
  root.select = (v) => select(Math.max(0, options.findIndex((o) => o.value === v)), false);
  return root;
}

/** Single-choice chips. options: [{ value, label, icon }] */
export function chips(options, { value, onChange, label } = {}) {
  const root = h("div", { class: "th-chips", role: "radiogroup", "aria-label": label });
  const btns = options.map((o) => h("button", { type: "button", class: "th-chip", role: "radio", dataset: { value: o.value },
    "aria-checked": String(o.value === value), onclick: () => pick(o.value) }, o.icon && icon(o.icon, { size: 16 }), o.label));
  function pick(v) { btns.forEach((b) => b.setAttribute("aria-checked", String(b.dataset.value === v))); onChange?.(v); }
  root.append(...btns);
  return root;
}

/** Labelled field wrapper with helper + error lines. */
export function field({ id, label, control, help, error, wide = false }) {
  const err = h("span", { class: "th-field__error", id: `${id}-err` }, icon("circle-alert", { size: 16 }), h("span", {}, error || ""));
  const root = h("div", { class: `th-field${wide ? " th-field--wide" : ""}`, dataset: { field: id } },
    h("label", { class: "th-field__label", for: id }, label), control,
    help && h("span", { class: "th-field__help" }, help), err);
  if (error) root.toggleAttribute("data-invalid", true);
  root.setError = (msg) => { root.toggleAttribute("data-invalid", !!msg); err.lastChild.textContent = msg || ""; };
  return root;
}

export function numberInput({ id, value = "", min, max, step = "any", unit, placeholder, required }) {
  const input = h("input", { class: `th-input th-num${unit ? " th-input--with-suffix" : ""}`, id, type: "number",
    inputmode: step === 1 ? "numeric" : "decimal", min, max, step, value, placeholder, required,
    "aria-describedby": `${id}-err` });
  return h("div", { class: "th-input-wrap" }, input, unit && h("span", { class: "th-input__suffix", "aria-hidden": "true" }, unit));
}

/** − n + stepper (44px). */
export function stepper({ id, value = 0, min = 0, max = 99, label }) {
  const input = h("input", { class: "th-num", id, type: "number", inputmode: "numeric", min, max, step: 1, value, "aria-describedby": `${id}-err` });
  const bump = (d) => { input.value = Math.max(min, Math.min(max, (+input.value || 0) + d)); input.dispatchEvent(new Event("input", { bubbles: true })); };
  return h("div", { class: "th-stepper" },
    h("button", { type: "button", "aria-label": `${label} −1`, onclick: () => bump(-1) }, icon("minus")),
    input,
    h("button", { type: "button", "aria-label": `${label} +1`, onclick: () => bump(1) }, icon("plus")));
}

/** Button with optional leading icon; setBusy(true) swaps icon for spinner, keeps width. */
export function button(label, { variant = "secondary", size = "", icon: ic, onclick, type = "button", attrs = {} } = {}) {
  const b = h("button", { type, class: `th-btn th-btn--${variant}${size ? ` th-btn--${size}` : ""}`, onclick, ...attrs },
    ic && icon(ic, { size: size === "lg" ? 20 : 16 }), label && h("span", {}, label));
  b.setBusy = (on) => { b.toggleAttribute("aria-busy", on); if (on) b.style.inlineSize = `${b.offsetWidth}px`; else b.style.inlineSize = ""; };
  return b;
}
