// Share link and comparison modal. (The printed report was removed 2026-12-13 at the owner's request.)
import { h } from "../shared/ui/dom.js";
import { t, current as lang } from "../shared/ui/i18n.js";
import { moneyNode, num, unitLabel } from "../shared/ui/format.js";
import { modal, toast } from "../shared/ui/feedback.js";
import { button } from "../shared/ui/controls.js";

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
