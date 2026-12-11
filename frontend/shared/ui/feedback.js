// States (spec v2 §3): skeleton, empty, error banner, toast, modal, bottom sheet.
import { h } from "./dom.js";
import { icon } from "./icons.js";
import { t } from "./i18n.js";
import { button } from "./controls.js";

export function skeleton(kind = "result") {
  const line = (cls) => h("span", { class: `th-skeleton ${cls}` });
  const tiles = h("div", { class: "th-skel-tiles" }, line(""), line(""), line(""));
  const body = kind === "form"
    ? [line("th-skel-line th-skel-line--md"), line("th-skel-field"), line("th-skel-line th-skel-line--md"), line("th-skel-field"), line("th-skel-cta")]
    : [line("th-skel-line th-skel-line--md"), line("th-skel-line th-skel-line--lg"), line("th-skel-line"), tiles];
  return h("section", { class: "th-card th-stack", "aria-busy": "true", "aria-label": t("loading") }, body);
}

/** examples: [{ label, onClick }]; a number = that many placeholder chips while the city loads
 * (keeps the card's height so the form below does not jump; ledger L-17). */
export function emptyState(examples = []) {
  if (typeof examples === "number") {
    return h("section", { class: "th-card th-empty", "aria-busy": "true" },
      h("span", { class: "th-empty__icon" }, icon("map-pin", { size: 24 })),
      h("h2", { class: "th-empty__title" }, t("empty.title")),
      h("p", { class: "th-empty__hint" }, t("empty.hint")),
      h("div", { class: "th-chips", "data-variable": "" },
        Array.from({ length: examples }, () => h("span", { class: "th-chip th-chip--outline th-skeleton th-skel-chip" }))));
  }
  return h("section", { class: "th-card th-empty" },
    h("span", { class: "th-empty__icon" }, icon("map-pin", { size: 24 })),
    h("h2", { class: "th-empty__title" }, t("empty.title")),
    h("p", { class: "th-empty__hint" }, t("empty.hint")),
    examples.length > 0 && h("div", { class: "th-chips", "data-variable": "" },
      examples.map((e) => h("button", { type: "button", class: "th-chip th-chip--outline", onclick: e.onClick }, icon("map-pin", { size: 16 }), e.label))));
}

export function errorBanner(message, { onRetry, kind = "error" } = {}) {
  return h("div", { class: `th-banner${kind === "warning" ? " th-banner--warning" : ""}`, role: "alert" },
    icon(kind === "warning" ? "triangle-alert" : "circle-alert"), h("span", { class: "th-banner__msg" }, message),
    onRetry && button(t("error.retry"), { variant: "ghost", size: "sm", onclick: onRetry }));
}

/** Bottom-center toast, 4s (spec v2 §3). */
export function toast(message, { kind = "info", ms = 4000 } = {}) {
  let host = document.querySelector(".th-toasts");
  if (!host) document.body.append(host = h("div", { class: "th-toasts", role: "status", "aria-live": "polite" }));
  const el = h("div", { class: `th-toast th-toast--${kind}` }, icon(kind === "warning" ? "triangle-alert" : "info"), h("span", {}, message));
  host.append(el);
  setTimeout(() => { el.dataset.leaving = ""; setTimeout(() => el.remove(), 220); }, ms);
  return el;
}

/** Native <dialog>: focus trap + Esc built in. body/actions are nodes. */
export function modal({ title, body, actions = [] }) {
  const d = h("dialog", { class: "th-modal", "aria-labelledby": "th-modal-title" },
    h("div", { class: "th-modal__head" }, h("h2", { class: "th-modal__title", id: "th-modal-title" }, title),
      h("button", { type: "button", class: "th-btn th-btn--ghost th-btn--icon", "aria-label": t("close"), onclick: () => d.close() }, icon("x"))),
    h("div", { class: "th-modal__body" }, body),
    actions.length > 0 && h("div", { class: "th-modal__foot" }, actions));
  d.addEventListener("click", (e) => { if (e.target === d) d.close(); });
  d.addEventListener("close", () => d.remove());
  document.body.append(d);
  d.showModal();
  return d;
}

/** Mobile bottom sheet: peek / half / full by tap or drag on the handle. */
export function bottomSheet(panel, handle) {
  const states = ["peek", "half", "full"];
  const set = (s) => { panel.dataset.sheet = s; handle.setAttribute("aria-label", t(`sheet.${s}`)); };
  set(panel.dataset.sheet || "peek");
  let y0 = null;
  handle.addEventListener("click", () => set(states[(states.indexOf(panel.dataset.sheet) + 1) % 3]));
  handle.addEventListener("pointerdown", (e) => { y0 = e.clientY; handle.setPointerCapture(e.pointerId); });
  handle.addEventListener("pointerup", (e) => {
    if (y0 == null) return;
    const dy = e.clientY - y0, i = states.indexOf(panel.dataset.sheet);
    y0 = null;
    if (Math.abs(dy) >= 24) set(states[Math.max(0, Math.min(2, i + (dy < 0 ? 1 : -1)))]);
  });
  return { set };
}
