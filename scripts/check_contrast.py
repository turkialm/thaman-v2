"""WCAG AA contrast check for THAMAN design-token pairs (frontend/shared/tokens.css).
Run: python scripts/check_contrast.py   — exits 1 if any pair fails."""
import re, sys
from pathlib import Path

CSS = (Path(__file__).resolve().parent.parent / "frontend/shared/tokens.css").read_text()

def block(selector):
    m = re.search(re.escape(selector) + r"\s*\{(.*?)\n\}", CSS, re.S)
    return dict(re.findall(r"(--th-[\w-]+):\s*(#[0-9A-Fa-f]{6})", m.group(1)))

light = block(":root")
dark = {**light, **block(':root[data-theme="dark"]')}

def lum(h):
    c = [int(h[i:i+2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]

def ratio(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + .05) / (lb + .05)

# (foreground, background, minimum, use)
PAIRS = [
    ("text", "bg", 4.5, "body text on page"),
    ("text", "surface", 4.5, "body text on card"),
    ("text", "surface-2", 4.5, "input text"),
    ("text-muted", "surface", 4.5, "labels / captions"),
    ("text-muted-2", "surface-2", 4.5, "metric-tile labels"),
    ("text-muted", "bg", 4.5, "captions on page"),
    ("placeholder", "surface-2", 4.5, "input placeholder"),
    ("primary", "surface", 4.5, "price / links on card"),
    ("primary", "primary-100", 3.0, "icon in nearby-row chip (non-text)"),
    ("on-primary", "primary", 4.5, "primary button label"),
    ("on-primary", "primary-500", 4.5, "primary button hover"),
    ("on-accent", "accent", 4.5, "accent CTA label"),
    ("accent-600", "surface", 3.0, "accent text, large/UI"),
    ("teal", "surface", 3.0, "positive SHAP bar + value (600 weight)"),
    ("danger", "surface", 4.5, "error text"),
    ("danger-text", "danger-100", 4.5, "error banner text"),
    ("warning-text", "surface", 4.5, "warning text"),
    ("border-strong", "surface-2", 1.0, "input border (decorative ref)"),
    ("focus", "surface", 3.0, "focus ring"),
]

fails = 0
for theme, t in (("light", light), ("dark", dark)):
    print(f"\n{theme}")
    for fg, bg, need, use in PAIRS:
        if f"--th-{fg}" not in t or f"--th-{bg}" not in t:
            continue
        r = ratio(t[f"--th-{fg}"], t[f"--th-{bg}"])
        ok = r >= need
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'} {r:5.2f}:1 (need {need})  {fg} on {bg}  — {use}")
# Hard-coded AA overrides in components (results.css confidence chips, light theme)
for name, fg, bg in (("conf chip high", "#176B6B", light["--th-teal-100"]),
                     ("conf chip medium", "#7E6415", light["--th-accent-100"]),
                     ("conf chip low", light["--th-warning-text"], "#FCF0DE")):
    r = ratio(fg, bg); fails += r < 4.5
    print(f"  {'PASS' if r >= 4.5 else 'FAIL'} {r:5.2f}:1  {name}")
# Pairs whose foreground is a var() alias (resolved here)
for name, fg, bg in (("light accent CTA", light["--th-primary-900"], light["--th-accent"]),
                     ("light accent CTA hover", light["--th-primary-900"], light["--th-accent-600"])):
    r = ratio(fg, bg); fails += r < 4.5
    print(f"  {'PASS' if r >= 4.5 else 'FAIL'} {r:5.2f}:1  {name}")
print(f"\n{fails} failing pair(s)")
sys.exit(1 if fails else 0)
