// Number/currency formatting (spec v2 §4.2). Western digits in both languages.
import { h, svg } from "./dom.js";

const L = (lang) => (lang === "ar" ? "ar-SA-u-nu-latn" : "en-US");
export const money = (v, cur, lang) =>
  new Intl.NumberFormat(L(lang), { style: "currency", currency: cur, maximumFractionDigits: 0 }).format(v);
export const num = (v, lang, d = 0) => new Intl.NumberFormat(L(lang), { maximumFractionDigits: d }).format(v);
export const pct = (v, lang) =>
  new Intl.NumberFormat(L(lang), { style: "percent", signDisplay: "exceptZero", maximumFractionDigits: 0 }).format(v);
export const area = (v, unit, lang) =>
  `${num(v, lang)} ${unit === "m2" ? (lang === "ar" ? "م²" : "m²") : (lang === "ar" ? "قدم²" : "sq ft")}`;
export const unitLabel = (unit, lang) => area(0, unit, lang).replace(/^0\s/, "");

/* Saudi riyal sign U+20C1 as inline SVG — Plex has no glyph yet. Outline from
   "Saudi Riyal Font" © Emran Alhaddad, SIL OFL 1.1 (DECISIONS D13). The path is already in SVG
   (y-down) coordinates: do not flip it (L-34). */
const RIYAL_D = "M750,1119 C730,1163,716,1211,711,1262 C711,1262,1136,1172,1136,1172 C1156,1127,1169,1079,1174,1028 C1174,1028,750,1119,750,1119Z M1136,901 C1136,901,1136,901,1136,901 C1156,857,1169,809,1174,758 C1174,758,843,828,843,828 C843,828,843,693,843,693 C843,693,1136,631,1136,631 C1156,587,1169,538,1174,488 C1174,488,843,558,843,558 C843,558,843,72,843,72 C793,100,748,138,711,183 C711,183,711,586,711,586 C711,586,579,614,579,614 C579,614,579,6,579,6 C528,34,483,72,447,117 C447,117,447,642,447,642 C447,642,151,705,151,705 C131,750,117,798,112,849 C112,849,447,777,447,777 C447,777,447,948,447,948 C447,948,88,1024,88,1024 C68,1068,55,1117,50,1167 C50,1167,425,1088,425,1088 C456,1081,482,1063,499,1038 C499,1038,568,936,568,936 C568,936,568,936,568,936 C575,926,579,913,579,899 C579,899,579,749,579,749 C579,749,711,721,711,721 C711,721,711,992,711,992 C711,992,1136,901,1136,901Z";
const SVG_SIGN = new Set();   // currency codes drawn with the inline sign (set from city config)
export const useSvgSign = (code) => SVG_SIGN.add(code);

export function riyalIcon(label) {
  const el = svg(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="40 0 1150 1280" class="th-riyal" role="img" aria-label="${label}">
    <path fill="currentColor" d="${RIYAL_D}"/></svg>`);
  return el;
}

/** Money as a node: number + currency mark placed per locale. Riyal uses the SVG sign. */
export function moneyNode(v, cur, lang, { signed = false } = {}) {
  const parts = new Intl.NumberFormat(L(lang), { style: "currency", currency: cur, currencyDisplay: "code",
    maximumFractionDigits: 0 }).formatToParts(Math.abs(Math.round(v)));
  const digits = parts.filter((p) => !["currency", "literal"].includes(p.type)).map((p) => p.value).join("");
  const sign = signed ? (v >= 0 ? "+" : "−") : v < 0 ? "−" : "";
  const curFirst = parts.findIndex((p) => p.type === "currency") < parts.findIndex((p) => p.type === "integer");
  if (!SVG_SIGN.has(cur)) return h("bdi", { class: "th-money" }, sign + money(Math.abs(v), cur, lang));
  const mark = h("span", { class: "th-money__cur" }, riyalIcon(cur));
  const n = h("span", { class: "th-money__num" }, sign + digits);
  return h("bdi", { class: "th-money" }, ...(curFirst && lang !== "ar" ? [mark, n] : [n, mark]));
}
