// THAMAN logo (spec v2 §2.1): pin on a 24×24 grid, three ascending bars cut-out.
// The lockup never mirrors in RTL. Variants: full | compact | icon; mono = white.
import { h, svg } from "./dom.js";

const PIN = "M12 2a8 8 0 0 0-8 8c0 5.6 6.6 11.3 7.3 11.9a1 1 0 0 0 1.4 0C13.4 21.3 20 15.6 20 10a8 8 0 0 0-8-8Z";
const BARS = [[7.5, 11, 3], [11, 8.5, 5.5], [14.5, 6, 8]];
let seq = 0;

/** The mark alone. title "" → decorative (inside a labelled lockup). */
export function mark({ size = 28, mono = false, outline = false, title = "THAMAN" } = {}) {
  const bars = (fill) => BARS.map(([x, y, hh]) => `<rect x="${x}" y="${y}" width="2" height="${hh}" rx=".5" fill="${fill}"/>`).join("");
  const a11y = title ? `role="img" aria-label="${title}"` : 'aria-hidden="true" focusable="false"';
  const open = `<svg xmlns="http://www.w3.org/2000/svg" class="th-logo__mark" viewBox="0 0 24 24" width="${size}" height="${size}" ${a11y}>`;
  if (mono) {
    const id = `th-cut-${++seq}`;
    return svg(`${open}<defs><mask id="${id}"><rect width="24" height="24" fill="#fff"/>${bars("#000")}</mask></defs>` +
      `<path d="${PIN}" fill="currentColor" mask="url(#${id})"/></svg>`);
  }
  const stroke = outline ? ' stroke="var(--th-marker-outline)" stroke-width="2" paint-order="stroke"' : "";
  return svg(`${open}<path d="${PIN}" fill="var(--th-primary)"${stroke}/>${bars("var(--th-accent)")}</svg>`);
}

export function logo({ variant = "full", mono = false, size = 28 } = {}) {
  const cls = `th-logo th-logo--${variant}${mono ? " th-logo--mono" : ""}`;
  if (variant === "icon") return h("span", { class: cls }, mark({ size, mono }));
  return h("span", { class: cls, role: "img", "aria-label": "THAMAN ثمن" },
    mark({ size, mono, title: "" }),
    h("span", { class: "th-logo__en", "aria-hidden": "true" }, "THAMAN"),
    variant === "full" && h("span", { class: "th-logo__divider", "aria-hidden": "true" }),
    variant === "full" && h("span", { class: "th-logo__ar", lang: "ar", "aria-hidden": "true" }, "ثمن"));
}
