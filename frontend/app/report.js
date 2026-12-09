// Share link, comparison modal, printed report (spec v2 §3 Report: @media print + window.print()).
import { h, replace } from "../shared/ui/dom.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { moneyNode, num, unitLabel } from "../shared/ui/format.js";
import { logo } from "../shared/ui/logo.js";
import { resultCard } from "../shared/ui/result.js";
import { shapChart } from "../shared/ui/shap.js";
import { modal, toast } from "../shared/ui/feedback.js";
import { button } from "../shared/ui/controls.js";
import { describer } from "./results.js";

export async function share(url) {
  try {
    if (navigator.share && matchMedia("(max-width: 639px)").matches) await navigator.share({ title: "THAMAN", url });
    else { await navigator.clipboard.writeText(url); toast(t("result.copied")); }
  } catch (_) { /* user cancelled */ }
}

/* ── Comparison (per browser session) ──────────────────────────────── */
const KEY = "th-compare";
const loadList = () => { try { return JSON.parse(sessionStorage.getItem(KEY) || "[]"); } catch (_) { return []; } };
const saveList = (l) => { try { sessionStorage.setItem(KEY, JSON.stringify(l)); } catch (_) {} };

export function addToCompare(entry) {
  const list = loadList();
  if (!list.some((c) => JSON.stringify(c) === JSON.stringify(entry))) list.push(entry);
  saveList(list);
  openCompare(list);
}

function openCompare(list) {
  const L = lang(), head = ["form.location", "result.area", "compareCols.perUnit", "compareCols.value"].map((k) => h("th", {}, t(k)));
  const rows = list.map((c) => h("tr", {},
    h("td", {}, h("bdi", {}, c.place), h("br"), h("span", { class: "th-xs th-muted" }, t(`types.${c.type}`))),
    h("td", { class: "th-num" }, h("bdi", {}, num(c.area, L), " ", unitLabel(c.unit, L))),
    h("td", { class: "th-num" }, c.ppu == null ? "—" : moneyNode(c.ppu, c.currency, L)),
    h("td", { class: "th-num" }, moneyNode(c.prediction, c.currency, L))));
  const body = h("div", {}, h("table", { class: "th-compare-table" }, h("thead", {}, h("tr", {}, head)), h("tbody", {}, rows)),
    list.length < 2 && h("p", { class: "th-muted th-sm" }, t("compare.empty")));
  const d = modal({ title: t("compare.title"), body, actions: [
    button(t("compare.clear"), { variant: "ghost", onclick: () => { saveList([]); d.close(); } }),
    button(t("close"), { variant: "primary", onclick: () => d.close() })] });
}

/* ── Printed report ───────────────────────────────────────────────── */
function featureTable(rows) {
  return h("section", { class: "th-card" }, h("h2", { class: "th-card__title" }, t("report.features")),
    h("table", { class: "th-report__table" }, h("tbody", {}, rows.map(([k, v]) => h("tr", {}, h("td", {}, k), h("td", {}, h("bdi", {}, v)))))));
}

/** Builds #report, moves the live map into it for the snapshot, prints, restores. */
export function printReport({ reportEl, mapEl, map, r, meta, city, loc, rows }) {
  const date = new Intl.DateTimeFormat(lang() === "ar" ? "ar-SA-u-nu-latn-ca-gregory" : "en-GB", { dateStyle: "long" }).format(new Date());
  const slot = h("div", { class: "th-report__map" });
  const chart = r.shap.length && r.base_value != null ? shapChart(r, describer(meta)) : null;
  replace(reportEl,
    h("div", { class: "th-report__head" }, logo({ variant: "full" }),
      h("div", { class: "th-report__meta" }, h("div", {}, city.name[lang()] || city.name.en), h("div", {}, `${t("report.generated")}: `, h("bdi", {}, date)))),
    h("h1", { class: "th-report__title" }, t("report.title")), resultCard(r), slot, chart, featureTable(rows),
    h("p", { class: "th-report__foot" }, t("report.disclaimer")));
  reportEl.querySelector("[aria-hidden] .th-money")?.replaceWith(moneyNode(r.prediction, r.currency, lang()));
  reportEl.querySelectorAll(".th-shap__fill").forEach((f) => { f.style.inlineSize = `${f.dataset.w}%`; });
  const home = mapEl.parentNode, next = mapEl.nextSibling, view = { c: map.getCenter(), z: map.getZoom() };
  const theme = document.documentElement.dataset.theme;
  slot.append(mapEl);
  document.documentElement.dataset.theme = "light";   // reports always print light
  map.invalidateSize({ animate: false });
  map.setView([loc.lat, loc.lon], 15, { animate: false });
  const restore = () => {
    home.insertBefore(mapEl, next);
    document.documentElement.dataset.theme = theme;
    map.invalidateSize({ animate: false });
    map.setView(view.c, view.z, { animate: false });
    window.removeEventListener("afterprint", restore);
  };
  window.addEventListener("afterprint", restore);
  setTimeout(() => window.print(), 900);   // let tiles load
}
