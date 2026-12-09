// Location search (spec v2 §3): combobox ARIA pattern, ≤ 6 results, "/" shortcut.
import { h, replace } from "./dom.js";
import { icon } from "./icons.js";
import { t } from "./i18n.js";

let uid = 0;

function highlight(text, q) {
  const i = text.toLowerCase().indexOf(q.toLowerCase());
  return i < 0 || !q ? [text] : [text.slice(0, i), h("mark", {}, text.slice(i, i + q.length)), text.slice(i + q.length)];
}

function option(r, i, active, q, id) {
  return h("li", { class: "th-search__result", role: "option", id: `${id}-o${i}`, "aria-selected": String(i === active), dataset: { i } },
    icon("map-pin"), h("span", {}, h("span", { class: "th-search__primary" }, highlight(r.primary, q)),
      h("br"), h("span", { class: "th-search__secondary" }, r.secondary || "")));
}

/** Owns the listbox: which items are shown and which one is active. */
function listController(list, input, id) {
  let items = [], active = -1;
  function show(next, act, q) {
    items = next; active = act;
    replace(list, ...items.map((r, i) => option(r, i, active, q, id)),
      !items.length && q.length > 2 ? h("li", { class: "th-search__empty" }, t("search.none")) : null);
    input.setAttribute("aria-expanded", String(items.length > 0));
    input.setAttribute("aria-activedescendant", active >= 0 ? `${id}-o${active}` : "");
  }
  function keys(e, pick) {
    const q = input.value.trim();
    if ((e.key === "ArrowDown" || e.key === "ArrowUp") && items.length) {
      e.preventDefault();
      show(items, (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length, q);
    } else if (e.key === "Enter") { e.preventDefault(); pick(active >= 0 ? active : 0); }
    else if (e.key === "Escape") show([], -1, "");
  }
  return { show, keys, items: () => items };
}

/** fetchResults(q) → Promise<[{primary, secondary, lat, lon}]>; onPick(result). */
export function search({ fetchResults, onPick, debounce = 300 }) {
  const id = `th-s${++uid}`;
  const input = h("input", { class: "th-search__input", type: "search", autocomplete: "off", spellcheck: "false",
    role: "combobox", "aria-autocomplete": "list", "aria-expanded": "false", "aria-controls": `${id}-list`,
    placeholder: t("search.placeholder"), "aria-label": t("search.label") });
  const list = h("ul", { class: "th-search__results", id: `${id}-list`, role: "listbox" });
  const root = h("div", { class: "th-search" },
    h("div", { class: "th-search__box" }, icon("search"), input,
      h("button", { type: "button", class: "th-btn th-btn--ghost th-btn--icon th-btn--sm th-search__clear", "aria-label": t("search.clear"),
        onclick: () => { input.value = ""; root.removeAttribute("data-filled"); show([], -1, ""); input.focus(); } }, icon("x", { size: 16 })),
      h("kbd", { class: "th-search__kbd", title: t("search.hint") }, "/")),
    list);
  const ctl = listController(list, input, id);
  const show = ctl.show;
  let timer = null, seq = 0;
  const pick = (i) => { const r = ctl.items()[i]; if (!r) return; input.value = r.primary; show([], -1, ""); onPick(r); };
  input.addEventListener("input", () => {
    root.toggleAttribute("data-filled", !!input.value);
    clearTimeout(timer);
    const q = input.value.trim(), mine = ++seq;
    if (q.length < 3) return show([], -1, q);
    timer = setTimeout(async () => {
      const res = await fetchResults(q).catch(() => []);
      if (mine === seq) show(res.slice(0, 6), -1, q);
    }, debounce);
  });
  input.addEventListener("keydown", (e) => ctl.keys(e, pick));
  list.addEventListener("mousedown", (e) => { const li = e.target.closest("[data-i]"); if (li) { e.preventDefault(); pick(+li.dataset.i); } });
  input.addEventListener("blur", () => setTimeout(() => show([], -1, ""), 150));
  root.focusInput = () => input.focus();
  return root;
}

/** "/" focuses the first search box on the page (desktop shortcut). */
export function bindSlashShortcut() {
  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || /input|textarea|select/i.test(document.activeElement?.tagName || "")) return;
    const box = document.querySelector(".th-search__input");
    if (box && box.offsetParent) { e.preventDefault(); box.focus(); }
  });
}
