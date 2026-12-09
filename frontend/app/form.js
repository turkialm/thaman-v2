// Property form, built entirely from /api/{city}/meta (spec v2 §3 Form).
import { h, replace } from "../shared/ui/dom.js";
import { icon } from "../shared/ui/icons.js";
import { t, has } from "../shared/ui/i18n.js";
import { num, unitLabel } from "../shared/ui/format.js";
import { chips, field, numberInput, stepper, button } from "../shared/ui/controls.js";
import { request } from "./api.js";

/** [label, value] rows of the entered fields, as the form shows them (printed report). */
export function enteredRows(meta, values, lang) {
  const defs = [...(meta.fields || []), ...(meta.more_fields || [])];
  return Object.entries(values).filter(([, v]) => v !== "" && v != null).map(([k, v]) => {
    const f = defs.find((d) => d.id === k);
    if (!f) return [k, String(v)];
    const label = f.kind === "bldgclass" ? t("form.bldgclass") : fieldLabel(f);
    if (f.options) return [label, has(`options.${k}.${v || "empty"}`) ? t(`options.${k}.${v || "empty"}`) : String(v)];
    const unit = unitFor(f, meta, lang);
    return [label, unit ? `${num(Number(v), lang)} ${unit}` : String(v)];
  });
}

const fieldLabel = (f) => (has(`fieldLabels.${f.id}`) ? t(`fieldLabels.${f.id}`) : t(`form.${f.id}`));
export function unitFor(f, meta, lang) {
  return f.unit === "area" ? unitLabel(meta.area_unit, lang) : f.unit === "years" ? t("unit.years") : f.unit === "currency" ? meta.currency : "";
}

function control(f, meta, state, lang) {
  const id = `f-${f.id}`, v = state.values[f.id] ?? f.value ?? "";
  if (f.kind === "stepper") return stepper({ id, value: v, min: f.min, max: f.max, label: fieldLabel(f) });
  if (f.kind === "select") {
    return h("div", { class: "th-select-wrap" }, h("select", { class: "th-select", id },
      f.options.map((o) => h("option", { value: o, selected: String(v) === o || null }, t(`options.${f.id}.${o || "empty"}`)))), icon("chevron-down"));
  }
  if (f.kind === "bldgclass") return h("input", { class: "th-input th-num", id, type: "text", maxlength: 2, value: v, placeholder: "A1", list: `${id}-list` });
  return numberInput({ id, value: v, min: f.min, max: f.max, step: f.int ? 1 : "any", unit: unitFor(f, meta, lang), placeholder: f.placeholder, required: f.required });
}

function fieldNode(f, meta, state, lang) {
  const help = f.kind === "bldgclass" ? t("form.bldgclassHelp") : has(`fieldHelp.${f.id}`) ? t(`fieldHelp.${f.id}`) : !f.required ? t("form.optional") : null;
  return field({ id: `f-${f.id}`, label: f.kind === "bldgclass" ? t("form.bldgclass") : fieldLabel(f), control: control(f, meta, state, lang), help, wide: f.kind === "bldgclass" });
}

/** Renders into formEl. state = { type, values, loc }. Returns { read() } for validation. */
export function renderForm(formEl, meta, state, lang, onSubmit) {
  state.type ??= meta.property_types[0].id;
  const types = chips(meta.property_types.map((p) => ({ value: p.id, label: t(`types.${p.id}`), icon: p.icon })),
    { value: state.type, label: t("form.type"), onChange: (v) => pickType(formEl, meta, state, v) });
  types.setAttribute("data-variable", "");   // chip count differs by city (DECISIONS D7)
  const submit = button(state.loc ? t("form.submit") : t("form.pickFirst"), { variant: "accent", size: "lg", type: "submit", icon: "sparkles",
    attrs: { class: "th-btn th-btn--accent th-btn--lg th-btn--block", id: "submit", disabled: !state.loc || null } });
  replace(formEl,
    h("h2", { class: "th-form-title", id: "formTitle" }, t("form.title")),
    h("div", { class: "th-field" }, h("span", { class: "th-field__label" }, t("form.location")), h("div", { class: "th-location", id: "locLine" })),
    h("fieldset", { class: "th-field th-fieldset" }, h("legend", { class: "th-field__label" }, t("form.type")), types),
    h("div", { class: "th-form-grid", "data-variable": "" }, meta.fields.map((f) => fieldNode(f, meta, state, lang))),
    meta.more_fields.length > 0 && h("details", { class: "th-disclosure" },
      h("summary", {}, icon("chevron-down", { size: 16 }), h("span", {}, t("form.more"))),
      h("div", { class: "th-disclosure__body th-form-grid" }, meta.more_fields.map((f) => fieldNode(f, meta, state, lang)))),
    submit);
  bldgClassList(formEl, meta);
  formEl.onsubmit = (e) => { e.preventDefault(); onSubmit(); };
  return { read: () => readForm(formEl, meta, lang) };
}

function pickType(formEl, meta, state, v) {
  state.type = v;
  const def = meta.property_types.find((p) => p.id === v)?.defaults || {};
  for (const [k, val] of Object.entries(def)) { const el = formEl.querySelector(`#f-${k}`); if (el) el.value = val; }
}

async function bldgClassList(formEl, meta) {
  const input = formEl.querySelector("#f-bldgclass");
  if (!input || !meta.market?.bldgclasses) return;
  const { bldgclasses = [] } = await request(meta.market.bldgclasses).catch(() => ({}));
  input.after(h("datalist", { id: `${input.id}-list` }, bldgclasses.map((c) => h("option", { value: c }))));
}

function rangeError(f, v, meta, lang) {
  if (v === "") return f.required ? t("form.required") : "";
  const n = +v;
  if (Number.isFinite(n) && n >= f.min && n <= f.max && (!f.int || Number.isInteger(n))) return "";
  if (f.unit === "area") return t("form.areaRange", { min: num(f.min, lang), max: num(f.max, lang), unit: unitLabel(meta.area_unit, lang) });
  if (f.unit === "years") return t("form.ageRange", { max: f.max });
  return f.id === "year" ? t("form.yearRange", { min: f.min, max: f.max }) : t("form.intRange", { min: f.min, max: f.max });
}

/** Validate; returns values or null (errors shown inline, first invalid field focused). */
function readForm(formEl, meta, lang) {
  const values = {};
  let first = null;
  for (const f of [...meta.fields, ...meta.more_fields]) {
    const el = formEl.querySelector(`#f-${f.id}`);
    if (!el) continue;
    values[f.id] = el.value.trim();
    if (f.kind === "select" || f.kind === "bldgclass") continue;
    const msg = rangeError(f, values[f.id], meta, lang), wrap = el.closest(".th-field");
    wrap.setError?.(msg) ?? wrap.toggleAttribute("data-invalid", !!msg);
    el.toggleAttribute("aria-invalid", !!msg);
    if (msg && !first) first = el;
  }
  first?.focus();
  return first ? null : values;
}

/** Location line under the form title. */
export function renderLocation(formEl, loc, lang) {
  const line = formEl.querySelector("#locLine");
  if (!line) return;
  line.toggleAttribute("data-set", !!loc);
  replace(line, icon("map-pin"), h("span", { class: "th-location__text" }, loc
    ? [h("bdi", {}, loc.label), h("span", { class: "th-location__sub" }, h("bdi", {}, loc.sub), " · ",
        h("bdi", { class: "th-num" }, `${num(loc.lat, lang, 5)}, ${num(loc.lon, lang, 5)}`))]
    : t("form.locationNone")));
}
