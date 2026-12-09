"""
Prototype: structured features from raw Haraj/Bayut listing description text.

Two tiers:
  - rule_based_features(desc)  — regex/keyword extraction, zero setup, runs today.
  - llm_features(desc)         — calls an LLM to extract nuanced signal
                                 (finish quality, distress-sale tone, etc).
                                 Requires ANTHROPIC_API_KEY; raises if unset.

Standalone by design — does not touch scrape_saudi_listings.py's CSV_COLUMNS
contract or the training pipeline. Wire the output in as new training columns
only after validating lift on a held-out sample.
"""
import argparse
import json
import os
import re
from pathlib import Path

RULE_PATTERNS: dict[str, str] = {
    "renovated":        r"مجدد|ريف مؤخرا|تم تجديد|جديد بالكامل",
    "super_lux_finish":  r"سوبر لوكس|سوبرلوكس|فاخر جدا|تشطيب راقي",
    "has_view":          r"إطلالة|فيو|فيوه",
    "corner_lot":        r"زاوية|زاويه",
    "negotiable_price":  r"قابل للتفاوض|قابل تفاوض|سعر قابل",
    "urgent_sale":       r"مستعجل|بيع سريع|مطلوب البيع",
    "near_amenities":    r"قريب من|بجانب|جوار",
    "furnished":         r"مفروش|مؤثث",
}
_COMPILED = {k: re.compile(v) for k, v in RULE_PATTERNS.items()}


def rule_based_features(desc: str) -> dict[str, int]:
    if not desc:
        return {k: 0 for k in RULE_PATTERNS}
    return {k: int(bool(rx.search(desc))) for k, rx in _COMPILED.items()}


def llm_features(desc: str, model: str = "claude-sonnet-5-5") -> dict:
    """
    Structured extraction beyond keyword matching (finish quality tier,
    floor level, distress-sale likelihood). Needs ANTHROPIC_API_KEY.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not set — this tier is not runnable in this "
            "environment. rule_based_features() works without it."
        )
    import anthropic  # local import: optional dependency, not in requirements.txt yet

    client = anthropic.Anthropic(api_key=api_key)
    prompt = (
        "Extract these fields from the Arabic real-estate listing description "
        "as compact JSON only, no prose: finish_quality (0-3, 0=unknown/basic, "
        "3=super lux), distress_sale (0/1), floor_level (int or null), "
        "notable_amenities (list of short strings).\n\nDescription:\n" + desc
    )
    resp = client.messages.create(
        model=model, max_tokens=200, messages=[{"role": "user", "content": prompt}]
    )
    return json.loads(resp.content[0].text)


def score_sample(descriptions: list[dict], use_llm: bool = False) -> list[dict]:
    out = []
    for row in descriptions:
        desc = row.get("description", "")
        feats = rule_based_features(desc)
        if use_llm:
            try:
                feats["llm"] = llm_features(desc)
            except RuntimeError as e:
                feats["llm_error"] = str(e)
        out.append({"listing_id": row.get("listing_id"), **feats})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="JSONL file with {listing_id, description} rows")
    ap.add_argument("--llm", action="store_true", help="also run the LLM-extraction tier")
    args = ap.parse_args()

    with args.input.open(encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    results = score_sample(rows, use_llm=args.llm)

    hit_rates = {
        k: sum(r.get(k, 0) for r in results) / len(results)
        for k in RULE_PATTERNS
    }
    print(f"n={len(results)} listings")
    for k, rate in sorted(hit_rates.items(), key=lambda kv: -kv[1]):
        print(f"  {k:20s} {rate:5.1%} hit rate")


if __name__ == "__main__":
    main()
