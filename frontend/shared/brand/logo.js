/* THAMAN logo as inline SVG + HTML wordmark (spec §2.2).
   Usage:  el.innerHTML = THBrand.logo({ variant: "full" | "compact" | "icon", mono: false, size: 28 })
   The mark is drawn on a 24×24 grid; the wordmark uses the page's IBM Plex fonts. */
(function (global) {
  "use strict";

  const PIN = "M12 2a8 8 0 0 0-8 8c0 5.6 6.6 11.3 7.3 11.9a1 1 0 0 0 1.4 0C13.4 21.3 20 15.6 20 10a8 8 0 0 0-8-8Z";
  const BARS = [
    { x: 7.5, y: 11, h: 3 },
    { x: 11, y: 8.5, h: 5.5 },
    { x: 14.5, y: 6, h: 8 },
  ];
  let maskSeq = 0;

  function mark({ mono = false, size = 28, title = "THAMAN", outline = false } = {}) {
    // Decorative inside a labelled lockup (title ""), an image with a name otherwise
    const a11y = title ? `role="img" aria-label="${title}"` : 'aria-hidden="true" focusable="false"';
    const bars = (fill) =>
      BARS.map((b) => `<rect x="${b.x}" y="${b.y}" width="2" height="${b.h}" rx=".5" fill="${fill}"/>`).join("");
    if (mono) {
      const id = `th-cut-${++maskSeq}`;
      return `<svg class="th-logo__mark" viewBox="0 0 24 24" width="${size}" height="${size}" ${a11y}>` +
        `<defs><mask id="${id}"><rect width="24" height="24" fill="#fff"/>${bars("#000")}</mask></defs>` +
        `<path d="${PIN}" fill="currentColor" mask="url(#${id})"/></svg>`;
    }
    return `<svg class="th-logo__mark" viewBox="0 0 24 24" width="${size}" height="${size}" ${a11y}>` +
      `<path d="${PIN}" fill="var(--th-primary, #0F2A44)"${outline ? ' stroke="#FFFFFF" stroke-width="2" paint-order="stroke"' : ""}/>` +
      `${bars("var(--th-accent, #C9A227)")}</svg>`;
  }

  function logo({ variant = "full", mono = false, size = 28 } = {}) {
    const m = mark({ mono, size, title: variant === "icon" ? "THAMAN" : "" });
    if (variant === "icon") return `<span class="th-logo th-logo--icon${mono ? " th-logo--mono" : ""}">${m}</span>`;
    const ar = variant === "full"
      ? `<span class="th-logo__divider" aria-hidden="true"></span><span class="th-logo__ar" lang="ar">ثمن</span>`
      : "";
    return `<span class="th-logo th-logo--${variant}${mono ? " th-logo--mono" : ""}" aria-label="THAMAN ثمن" role="img">` +
      `${m}<span class="th-logo__en" aria-hidden="true">THAMAN</span>${ar}</span>`;
  }

  global.THBrand = { logo, mark };
})(window);
