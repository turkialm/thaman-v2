// Batch valuation page: CSV → validate → POST meta.batch.endpoint → table + CSV export.
import { h, replace, $ } from "../shared/ui/dom.js";
import { icon } from "../shared/ui/icons.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { money, useSvgSign } from "../shared/ui/format.js";
import { segmented } from "../shared/ui/controls.js";
import { errorBanner } from "../shared/ui/feedback.js";
import { mountPage } from "../shared/ui/page.js";
import { CITIES, cityIds, getCity } from "../shared/cities.js";
import { getMeta, request } from "./api.js";

let city = getCity(new URLSearchParams(location.search).get("city")), meta, headers = [], rows = [], results = [];

function parseCSV(text) {
  const split = (l) => { const out = []; let cur = "", quoted = false;
    for (const ch of l) { if (ch === '"') quoted = !quoted; else if (ch === "," && !quoted) { out.push(cur); cur = ""; } else cur += ch; }
    out.push(cur); return out.map((x) => x.trim()); };
  const lines = text.replace(/^﻿/, "").split(/\r?\n/).filter((l) => l.trim());
  headers = split(lines[0] || "").map((x) => x.toLowerCase());
  rows = lines.slice(1, 51).map((l) => Object.fromEntries(split(l).map((v, i) => [headers[i], v])));
  showPreview();
}

function validate(r) {
  const b = meta.batch, [[s, w], [n, e]] = meta.coverage.bbox, lat = +r.latitude, lon = +r.longitude;
  if (!(lat >= s && lat <= n && lon >= w && lon <= e)) return t("batch.outside");
  for (const c of b.required) if (r[c] == null || r[c] === "") return t("batch.missing", { col: c });
  for (const c of b.required) if (!b.text.includes(c) && !Number.isFinite(+r[c])) return t("batch.notNumber", { col: c });
  if (b.region_column && !meta.regions.includes(String(r[b.region_column]))) return t("batch.badRegion", { col: b.region_column, values: meta.regions.join(", ") });
  return null;
}

function table(cols, data, bad) {
  return h("table", { class: "bt-table" }, h("thead", {}, h("tr", {}, cols.map((c) => h("th", {}, c.label)))),
    h("tbody", {}, data.map((d) => h("tr", { class: bad(d) ? "bt-row-bad" : null }, cols.map((c) => h("td", { class: c.num ? "num" : null }, h("bdi", {}, c.get(d))))))));
}

function showPreview() {
  const missing = meta.batch.required.filter((c) => !headers.includes(c)), errs = rows.map(validate), bad = errs.filter(Boolean).length;
  $("#btPreview").hidden = false;
  $("#btPreviewCount").textContent = t("batch.rows", { n: rows.length });
  replace($("#btStatus"), missing.length ? errorBanner(t("batch.missingCols", { cols: missing.join(", ") }))
    : bad ? errorBanner(t("batch.badRows", { n: bad }), { kind: "warning" }) : null);
  const cols = [{ label: "#", get: (d) => d.i + 1, num: true },
    ...meta.batch.required.map((c) => ({ label: c, get: (d) => d.r[c] ?? "", num: !meta.batch.text.includes(c) })),
    { label: t("batch.check"), get: (d) => d.e || t("batch.ok") }];
  replace($("#btPreviewTable"), table(cols, rows.map((r, i) => ({ r, i, e: errs[i] })), (d) => d.e));
  $("#btRun").disabled = !!missing.length || bad === rows.length || !rows.length;
}

function payloadRow(r) {
  const b = meta.batch, o = {};
  for (const c of [...b.required, ...b.optional]) {
    if (r[c] == null || r[c] === "") continue;
    o[c] = b.text.includes(c) ? r[c] : b.int.includes(c) ? Math.round(+r[c]) : +r[c];
  }
  return o;
}

async function run() {
  const valid = rows.map((r, i) => ({ r, i })).filter(({ r }) => !validate(r)), btn = $("#btRun"), bar = $("#btProgress");
  btn.setAttribute("aria-busy", "true"); bar.hidden = false; bar.firstElementChild.style.inlineSize = "35%";
  try {
    const res = await request(meta.batch.endpoint, { method: "POST", body: valid.map(({ r }) => payloadRow(r)) });
    bar.firstElementChild.style.inlineSize = "100%";
    results = res.results.map((x) => {
      const src = valid[x.index] || {};
      const f = meta.batch.response;   // field names per city come from /meta
      return x.error ? { i: src.i, error: x.error } : { i: src.i, value: x[f.value], low: x[f.low], high: x[f.high], place: x[f.place] || "" };
    });
    showResults();
  } catch (e) {
    replace($("#btStatus"), errorBanner(e.status === 422 ? t("batch.rejected") : t("error.network")));
  } finally { btn.removeAttribute("aria-busy"); setTimeout(() => { bar.hidden = true; }, 600); }
}

function showResults() {
  const fmt = (v) => money(v, meta.currency, lang());
  $("#btResults").hidden = false;
  $("#btResultsCount").textContent = t("batch.estimated", { n: results.filter((r) => !r.error).length });
  const cols = [{ label: "#", get: (d) => d.i + 1, num: true }, { label: t("batch.area"), get: (d) => d.place },
    { label: t("batch.value"), get: (d) => d.error || fmt(d.value), num: true },
    { label: t("batch.low"), get: (d) => (d.error ? "" : fmt(d.low)), num: true }, { label: t("batch.high"), get: (d) => (d.error ? "" : fmt(d.high)), num: true }];
  replace($("#btResultsTable"), table(cols, results, (d) => d.error));
  $("#btResults").scrollIntoView({ behavior: "smooth", block: "start" });
}

function download(name, text) {
  const a = h("a", { href: URL.createObjectURL(new Blob(["﻿" + text], { type: "text/csv;charset=utf-8" })), download: name });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function exportResults() {
  const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = results.map((r) => [...headers.map((c) => q(rows[r.i]?.[c])), r.value ?? "", r.low ?? "", r.high ?? "", q(r.place), q(r.error)].join(","));
  download(`thaman_${city.id}_results.csv`, [[...headers, "estimated_value", "low", "high", "area", "error"].join(","), ...lines].join("\n"));
}
function clearAll() { headers = []; rows = []; results = []; $("#btPreview").hidden = true; $("#btResults").hidden = true; $("#btFile").value = ""; }

function renderStatic() {
  const b = meta.batch, code = (x) => h("code", {}, x);
  // a space between chips gives the line break points (adjacent inline chips overflowed 390 px screens by 754 px)
  const codes = (xs) => xs.flatMap((x, i) => (i ? [" ", code(x)] : [code(x)]));
  replace($("#btCols"), `${t("batch.required")}: `, codes(b.required), h("br"), `${t("batch.optional")}: `, codes(b.optional),
    b.type_values && [h("br"), `${t("batch.typeValues", { column: b.required.find((c) => b.text.includes(c)) })}: `, codes(b.type_values), " ", t("batch.englishOk")]);
  replace($("#btDropIcon"), icon("download", { size: 24 }));
  replace($("#btTemplate"), icon("file-text", { size: 16 }), h("span", {}, t("batch.template")));
  replace($("#btExample"), icon("sparkles", { size: 16 }), h("span", {}, t("batch.example")));
  replace($("#btRun"), icon("sparkles"), h("span", {}, t("batch.run")));
  replace($("#btDownload"), icon("download", { size: 16 }), h("span", {}, t("batch.download")));
  replace($("#btCity"), segmented(cityIds.map((id) => ({ value: id, label: CITIES[id].name[lang()] || CITIES[id].name.en })),
    { value: city.id, onLight: true, label: t("city.switcher"), onChange: async (id) => { city = getCity(id); await loadCity(); clearAll(); } }));
}
async function loadCity() { meta = await getMeta(city); if (meta.currency_svg_sign) useSvgSign(meta.currency); renderStatic(); }

function bind() {
  $("#btFile").addEventListener("change", (e) => e.target.files[0]?.text().then(parseCSV));
  const drop = $("#btDrop");
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#btFile").click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.setAttribute("data-over", ""); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.removeAttribute("data-over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0]?.text().then(parseCSV));
  $("#btTemplate").onclick = () => download(`thaman_${city.id}_template.csv`, [...meta.batch.required, ...meta.batch.optional].join(",") + "\n");
  $("#btExample").onclick = () => parseCSV([meta.batch.required.join(","), ...meta.batch.example.map((r) => r.join(","))].join("\n"));
  $("#btRun").onclick = run;
  $("#btClear").onclick = clearAll;
  $("#btDownload").onclick = exportResults;
}

await mountPage({ current: "batch", onRender: () => meta && renderStatic() });
await loadCity();
bind();
