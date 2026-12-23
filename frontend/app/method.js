// "How we price" page: method, measured accuracy (read live from /metrics, so it always matches what the API
// serves), what the range means, limits, data sources. All text from i18n (method.*).
import { h, replace, $ } from "../shared/ui/dom.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { errorBanner } from "../shared/ui/feedback.js";
import { mountPage } from "../shared/ui/page.js";

let M = null, failed = false;

const LOC = () => (lang() === "ar" ? "ar-SA-u-nu-latn" : "en-US");      // Latin digits, as format.js
const pct = (v, d = 2) => (v == null || !Number.isFinite(+v) ? "–"
  : `${new Intl.NumberFormat(LOC(), { maximumFractionDigits: d, minimumFractionDigits: d }).format(+v)}%`);
const int = (v) => (v == null || v === "" ? "–" : new Intl.NumberFormat(LOC()).format(+v));

function table(head, rows, numCols = []) {
  return h("div", { class: "mt-table-wrap" }, h("table", { class: "mt-table" },
    h("thead", {}, h("tr", {}, head.map((c) => h("th", {}, c)))),
    h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h("td", { class: numCols.includes(i) ? "num" : null }, h("bdi", {}, c))))))));
}

function accuracyRows() {
  const r = M.riyadh || {}, j = M.jeddah || {}, live = (M.live_accuracy || {}).rows || [];
  const row = (id) => live.find((x) => x.id === id) || {};
  const rt = r.deed_by_type || {}, jt = j.by_type || {};
  const nb = row("nyc_buildings"), na = row("nyc_apartments");
  return [
    [t("method.city.riyadh"), t("method.acc.all"), pct(r.deed_medape), int(r.deed_n), t("method.acc.riyadhPeriod")],
    [t("method.city.riyadh"), t("method.acc.apartment"), pct((rt.apartment || {}).medape_pct), int((rt.apartment || {}).n), ""],
    [t("method.city.riyadh"), t("method.acc.plot"), pct((rt.residential_plot || {}).medape_pct), int((rt.residential_plot || {}).n), ""],
    [t("method.city.jeddah"), t("method.acc.all"), pct(j.deed_medape), int(j.deed_n), t("method.acc.jeddahPeriod")],
    [t("method.city.jeddah"), t("method.acc.apartment"), pct((jt.apartment || {}).medape), "–", ""],
    [t("method.city.jeddah"), t("method.acc.plot"), pct((jt.plot || {}).medape), "–", ""],
    [t("method.city.nyc"), t("method.acc.nycBuildings"), pct(nb.after), int(nb.n), nb.since ? t("method.acc.since", { d: nb.since }) : ""],
    [t("method.city.nyc"), t("method.acc.nycApartments"), pct(na.after), int(na.n), na.since ? t("method.acc.since", { d: na.since }) : ""],
  ];
}

function render() {
  replace($("#mtHow"), ["riyadh", "jeddah", "nyc", "common"].map((k) => h("li", {}, h("strong", {}, t(`method.how.${k}Name`)), " ", t(`method.how.${k}`))));
  replace($("#mtLimits"), ["notAppraisal", "smallApt", "riyadhPlot", "jeddahPlot", "villa", "stale", "jeddahTypes", "nycFrozen"]
    .map((k) => h("li", {}, t(`method.limits.${k}`))));
  replace($("#mtData"), table([t("method.data.source"), t("method.data.use"), t("method.data.licence")],
    ["moj", "rega", "gastat", "osm", "rcrc", "nycSales", "nycOpen", "acs", "overture"].map((k) =>
      [t(`method.data.${k}.name`), t(`method.data.${k}.use`), t(`method.data.${k}.licence`)])));
  if (failed) {
    replace($("#mtAcc"), errorBanner(t("method.loadError")));
    replace($("#mtRange"));
    return;
  }
  if (!M) return;
  replace($("#mtAcc"), table([t("method.acc.city"), t("method.acc.type"), t("method.acc.medape"), t("method.acc.n"), t("method.acc.period")], accuracyRows(), [2, 3]));
  const rg = (M.live_accuracy || {}).ranges || {};
  replace($("#mtRange"), table([t("method.acc.city"), t("method.range.level"), t("method.range.coverage"), t("method.range.width")],
    ["riyadh", "jeddah", "nyc"].map((c) => [t(`method.city.${c}`), pct((rg[c] || {}).level_pct, 0), pct((rg[c] || {}).coverage_pct, 1),
      `±${pct((rg[c] || {}).median_half_width_pct, 1)}`]), [1, 2, 3]));
}

const page = await mountPage({ current: "method", onRender: render });
try {
  const res = await fetch("/metrics");
  if (!res.ok) throw new Error(String(res.status));
  M = await res.json();
} catch (_) {
  failed = true;
}
page.render();
