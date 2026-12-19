"""
capture_deck_screens.py
=======================
Re-captures the defense-deck screenshots from the running app and records the
values shown, so slide titles can never drift from the pictures.

  python scripts/ui_checks/capture_deck_screens.py [--base URL] [--out DIR]

Defaults: base = live HF Space, out = final/ (the folder reports/build_pptx_v7.py reads).
Writes 01-main-ui.png, 02-nyc-prediction.png, 03-riyadh-prediction.png,
04-shap-waterfall.png, 06-swagger-api-docs.png, 07-jeddah-prediction.png and captions.json.
Viewport 1600x900 at 2x DPR → 3200x1800, same aspect as the deck frames.
"""
import argparse
import json
from datetime import date
from pathlib import Path

from playwright.sync_api import sync_playwright

LIVE = "https://turki-almurahhem-thaman.hf.space"
ROOT = Path(__file__).resolve().parents[2]
VIEW = {"width": 1600, "height": 900}

# example index in api/city_meta.py "examples" → which demo property each shot uses
NYC_EXAMPLE, RIYADH_EXAMPLE, JEDDAH_EXAMPLE = 0, 0, 0   # nyc1 = Bed-Stuy house (nyc2, a condo, is priced by building comparables: no SHAP drivers), ruh1 = Al Wurud villa, jed1 = Al Salamah apartment


def open_city(pg, base, city):
    pg.goto(f"{base}/ui?city={city}&lang=en", wait_until="networkidle", timeout=180_000)
    pg.wait_for_selector(".leaflet-tile-loaded", timeout=60_000)
    pg.wait_for_timeout(1500)


def predict_example(pg, idx):
    """Click the idx-th example chip (it sets location + auto-estimates); wait for the result to settle."""
    with pg.expect_response(lambda r: "/predict" in r.url and r.request.method == "POST", timeout=120_000) as resp:
        pg.locator(".th-empty .th-chip").nth(idx).click()
    body = resp.value.json()
    pg.wait_for_selector(".th-result__price", timeout=60_000)
    pg.wait_for_selector(".th-shap__row", timeout=60_000)
    pg.wait_for_timeout(2500)                          # count-up + bar animations finish
    pg.mouse.move(VIEW["width"] - 5, VIEW["height"] - 5)
    pg.evaluate("document.activeElement && document.activeElement.blur()")
    pg.evaluate("document.querySelector('.th-result').scrollIntoView({block: 'start'})")   # result card at top of sidebar
    pg.wait_for_timeout(300)
    return body


def shap_shot(pg, path, rows=4):
    """SHAP card clipped to header + top `rows` drivers (deck frame is landscape), no hover/focus state."""
    pg.mouse.move(VIEW["width"] - 5, VIEW["height"] - 5)
    pg.evaluate("document.activeElement && document.activeElement.blur()")
    card = pg.locator(".th-shap__row").first.locator("xpath=ancestor::section[1]")
    card.scroll_into_view_if_needed()
    pg.wait_for_timeout(400)
    c = card.bounding_box()
    last = pg.locator(".th-shap__row").nth(rows - 1).bounding_box()
    pad = 20
    pg.screenshot(path=path, clip={"x": c["x"], "y": c["y"], "width": c["width"],
                                   "height": last["y"] + last["height"] + pad - c["y"]})


KEYS = ("prediction", "low", "high", "price_per_unit", "area", "area_unit", "currency", "region", "model", "medape")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=LIVE)
    ap.add_argument("--out", default=str(ROOT / "final"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    cap = {"captured": date.today().isoformat(), "base": a.base}

    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport=VIEW, device_scale_factor=2, locale="en-US")
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))

        open_city(pg, a.base, "nyc")
        pg.screenshot(path=out / "01-main-ui.png")

        r = predict_example(pg, NYC_EXAMPLE)
        pg.screenshot(path=out / "02-nyc-prediction.png")
        shap_shot(pg, out / "04-shap-waterfall.png")
        cap["nyc"] = {k: r.get(k) for k in KEYS}

        open_city(pg, a.base, "riyadh")
        r = predict_example(pg, RIYADH_EXAMPLE)
        pg.screenshot(path=out / "03-riyadh-prediction.png")
        cap["riyadh"] = {k: r.get(k) for k in KEYS}

        open_city(pg, a.base, "jeddah")
        r = predict_example(pg, JEDDAH_EXAMPLE)
        pg.screenshot(path=out / "07-jeddah-prediction.png")
        cap["jeddah"] = {k: r.get(k) for k in KEYS}

        pg.goto(f"{a.base}/docs", wait_until="networkidle", timeout=120_000)
        pg.wait_for_selector(".opblock", timeout=60_000)
        pg.wait_for_timeout(800)
        pg.screenshot(path=out / "06-swagger-api-docs.png")
        cap["page_errors"] = errors
        b.close()

    (out / "captions.json").write_text(json.dumps(cap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(cap, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
