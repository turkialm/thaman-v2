"""Identity proof (spec v2 §9): NYC vs Riyadh render identically except for
regions marked [data-variable] (data, units, prices, city-specific rows).

For 390px and 1440px × EN/AR × light/dark (8 combinations) it loads the app
with an estimate in each city, hides every [data-variable] element with
visibility:hidden (layout kept, pixels removed), screenshots each shared
component and counts differing pixels between the two cities.
Run with the API on :8000:  python scripts/ui_checks/identity_proof.py
"""
import sys
from io import BytesIO

from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

BASE = "http://localhost:8000/ui"
STATE = {"nyc": "lat=40.6892&lon=-73.9442&type=A1&area=1800&age=55&floors=2&units=1",
         "riyadh": "lat=24.81&lon=46.64&type=apartment&area=130"}   # Al-Sahafa: current district data, no
# warning (a warning adds a paragraph to .th-result only for one city; Al-Wurud is stale since L-30)
COMPONENTS = [".th-topbar", ".th-map-controls", ".th-search__box", ".th-result", ".th-shap"]
LIFT = {".th-result", ".th-shap"}   # panel cards: position depends on city-specific content above
HIDE = "[data-variable]{visibility:hidden!important} .leaflet-pane,.leaflet-control-container{visibility:hidden!important}"


def grab(page, url):
    """Load once, hide variable regions, screenshot every shared component."""
    page.goto(url)
    page.wait_for_selector(".th-shap .th-shap__row", timeout=30000)
    page.wait_for_timeout(1500)          # count-up + bar growth finish
    page.add_style_tag(content=HIDE)
    page.wait_for_timeout(200)
    out = {}
    for sel in COMPONENTS:
        loc = page.locator(sel).first
        if not loc.is_visible():
            out[sel] = None
            continue
        if sel not in LIFT:   # chrome is already at fixed, whole-pixel positions
            # On mobile the floating map controls overlap the panel; hide the (city-specific,
            # sub-pixel-scrolled) panel content behind them so only the controls are compared.
            backdrop = page.add_style_tag(content=".th-panel .th-stack{visibility:hidden!important}") \
                if sel == ".th-map-controls" else None
            out[sel] = Image.open(BytesIO(loc.screenshot(animations="disabled"))).convert("RGB")
            if backdrop:
                backdrop.evaluate("el => el.remove()")
            continue
        # Compare the component itself: lift it (same width) to a whole-pixel origin so
        # city-specific content above it can't leave it on a different sub-pixel offset.
        page.evaluate("""(sel) => {
          const el = document.querySelector(sel), w = el.getBoundingClientRect().width;
          const box = Object.assign(document.createElement('div'), { id: 'th-proof' });
          Object.assign(box.style, { position: 'fixed', inset: '0 auto auto 0', width: w + 'px', zIndex: 2147483647,
            background: getComputedStyle(document.body).backgroundColor });
          document.getElementById('th-proof')?.remove();
          box.appendChild(el); document.body.appendChild(box);
        }""", sel)
        out[sel] = Image.open(BytesIO(page.locator("#th-proof").screenshot(animations="disabled"))).convert("RGB")
    return out


def diff(a, b):
    if a is None or b is None:
        return "hidden"
    if a.size != b.size:
        return f"size {a.size}≠{b.size}"
    return sum(1 for px in ImageChops.difference(a, b).get_flattened_data() if px != (0, 0, 0))


def main():
    rows, fails = [], 0
    with sync_playwright() as p:
        br = p.chromium.launch()
        for w in (390, 1440):
            for lang in ("en", "ar"):
                for theme in ("light", "dark"):
                    # 2× device pixels: Arabic line-height 1.75 lands components on half-pixel
                    # offsets; at 2× those are whole pixels, so offsets don't resample edges.
                    pg = br.new_page(viewport={"width": w, "height": 900}, is_mobile=w < 640, device_scale_factor=2)
                    shots = [grab(pg, f"{BASE}?city={c}&lang={lang}&theme={theme}&{q}&autorun=1") for c, q in STATE.items()]
                    for sel in COMPONENTS:
                        d = diff(shots[0][sel], shots[1][sel])
                        fails += d not in (0, "hidden")
                        rows.append((w, lang, theme, sel, d))
                    pg.close()
        br.close()
    for r in rows:
        print(f"{r[0]:>5} {r[1]} {r[2]:<5} {r[3]:<18} {r[4]}")
    print(f"\n{fails} component(s) differ")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
