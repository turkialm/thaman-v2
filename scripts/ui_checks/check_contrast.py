"""WCAG AA contrast check for THAMAN tokens (spec v2 §9).

Reads frontend/shared/tokens.css and checks every text/background pair the
components use, in both themes. Text ≥ 4.5:1, UI (borders, focus) ≥ 3:1.
Run: python scripts/ui_checks/check_contrast.py   — exits 1 if any pair fails.
"""
import re
import sys
from pathlib import Path

CSS = (Path(__file__).resolve().parents[2] / "frontend/shared/tokens.css").read_text()


def tokens(selector: str) -> dict:
    out = {}
    for block in re.findall(re.escape(selector) + r"\s*\{(.*?)\}", CSS, re.S):
        out.update(dict(re.findall(r"(--th-[\w-]+)\s*:\s*(#[0-9A-Fa-f]{6})", block)))
    return out


LIGHT = tokens(":root")
DARK = {**LIGHT, **tokens('[data-theme="dark"]')}
WHITE = "#FFFFFF"


def lum(hexv: str) -> float:
    c = [int(hexv[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def ratio(a: str, b: str) -> float:
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


TEXT, UI = 4.5, 3.0
PAIRS = [  # (foreground, background, minimum, where it is used)
    ("text", "bg", TEXT, "body on page"),
    ("text", "surface", TEXT, "body on card"),
    ("text", "surface-2", TEXT, "input value, metric tile"),
    ("text-muted", "bg", TEXT, "captions on page"),
    ("text-muted", "surface", TEXT, "labels on card"),
    ("text-muted", "surface-2", TEXT, "tile labels, placeholders"),
    ("primary", "surface", TEXT, "price, links, selected city segment"),
    ("primary", "primary-100", TEXT, "nearby icon chip, selected row"),
    ("on-primary", "primary", TEXT, "primary button, selected chip"),
    ("on-primary", "primary-500", TEXT, "primary button hover"),
    ("on-accent", "accent", TEXT, "accent CTA"),
    ("on-accent", "accent-hover", TEXT, "accent CTA hover"),
    ("accent-text", "surface", TEXT, "accent text on card"),
    ("accent-text", "accent-100", TEXT, "medium-confidence chip"),
    ("pos", "surface", TEXT, "SHAP raises value label"),
    ("pos", "pos-100", TEXT, "high-confidence chip"),
    ("neg", "surface", TEXT, "SHAP lowers value label, error text"),
    ("neg", "neg-100", TEXT, "error banner"),
    ("warn", "surface", TEXT, "warning text"),
    ("warn", "warn-100", TEXT, "low-confidence chip, warning banner"),
    ("on-topbar", "topbar", TEXT, "top bar text, toast"),
    ("on-neg", "neg", TEXT, "danger button"),
    ("border-input", "surface", UI, "input / secondary button border"),
    ("border-input", "surface-2", UI, "input border on its fill"),
    ("focus", "surface", UI, "focus ring on card"),
    ("focus", "bg", UI, "focus ring on page"),
]


def check(name: str, t: dict) -> int:
    fails = 0
    print(f"\n{name}")
    for fg, bg, need, use in PAIRS:
        a, b = t.get(f"--th-{fg}", WHITE if fg in ("on-neg",) else None), t.get(f"--th-{bg}")
        if a is None or b is None:
            print(f"  SKIP  {fg} on {bg} (not a hex token)")
            continue
        r = ratio(a, b)
        ok = r >= need
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'} {r:5.2f}:1 ≥{need}  {fg} on {bg} — {use}")
    return fails


failed = check("light", LIGHT) + check("dark", DARK)
print(f"\n{failed} failing pair(s)")
sys.exit(1 if failed else 0)
