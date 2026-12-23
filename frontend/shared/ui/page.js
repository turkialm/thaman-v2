// Shared chrome for secondary pages: top bar (no city switcher), theme, language.
// <div id="topbarSlot" style="display:contents"></div> + mountPage({ current: "batch" })
import { replace } from "./dom.js";
import { load, apply, current as lang } from "./i18n.js";
import { topbar, initTheme, setTheme } from "./topbar.js";

const LINKS = [
  { id: "app", href: "/ui", icon: "map-pin", key: "nav.app" },
  { id: "analytics", href: "/ui/charts.html", icon: "bar-chart-3", key: "nav.analytics" },
  { id: "batch", href: "/ui/batch.html", icon: "layers-2", key: "nav.batch" },
  { id: "method", href: "/ui/method.html", icon: "file-text", key: "nav.method" },
  { id: "api", href: "/docs", icon: "external-link", key: "nav.api", external: true },
];

/** Returns after strings are loaded. onRender runs on every language/theme change. */
export async function mountPage({ current = "", onRender = () => {} } = {}) {
  const q = new URLSearchParams(location.search);
  let saved = null;
  try { saved = localStorage.getItem("th-lang"); } catch (_) {}
  initTheme();
  if (q.get("theme")) setTheme(q.get("theme") === "dark" ? "dark" : "light", false);
  await load(q.get("lang") || saved || "en");
  const render = () => {
    replace(document.getElementById("topbarSlot"), topbar({
      links: LINKS.map((l) => ({ ...l, current: l.id === current })),
      onLang: async (l) => { try { localStorage.setItem("th-lang", l); } catch (_) {} await load(l); render(); },
      onTheme: () => { setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"); render(); },
    }));
    apply();
    onRender(lang());
  };
  render();
  return { render };
}
