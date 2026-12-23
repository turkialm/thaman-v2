# Riyadh: published accuracy and serving fits re-run with the L-48 scorer (2026-12-23, local)

L-48 (review fixes, 5559310) made `score_riyadh_deals_pit.py` send each deed with its own year and quarter. The files
built from those scores were not re-run, so the served size line, ranges and accuracy figures came from the
pre-L-48 scores. The re-run used the same scripts as the quarterly refresh; no model and no hub file changed:
`score_riyadh_deals_pit.py` → `fit_riyadh_size_adjustment.py` → `fit_conformal_riyadh.py` →
`build_riyadh_accuracy.py`. The v18-alone deed figure was re-scored too (seed 42, v18 for every type); before this
it was carried over from the old file.

## Riyadh figures (MedAPE %, 3,083 single 2026 Q1–Q2 deeds, seed 42 as served)

| | before | after |
|---|---|---|
| hybrid, all deeds | 24.25 | 24.27 |
| apartments / plots | 25.85 / 22.71 | 25.76 / 22.75 |
| clean deeds (no IQR outliers) | 22.56 | 22.61 |
| in-sample size fit | 24.03 | 24.17 |
| v18 alone | 25.28 (apt 25.85, plot 24.57) | 25.08 (25.76, 24.50) |
| size check Q2 (fit on Q1): before → after adjustment | 24.56 → 22.50 | 23.56 → 22.33 |

Size line:
- apartments: slope −0.4242 → −0.4235, level +0.6% → +0.3%;
- plots: slope −0.181 → −0.188, level +6.1% → +4.0%.

Ranges (served half-widths):
- apartments: d0 ±36 (unchanged), d1 ±76 → ±75, d2 ±153 → ±152, stale ±134 → ±126;
- plots: d0 ±68 → ±67, d1 ±54 → ±55, d2 ±93 → ±98, stale ±139 → ±133.

Q2 coverage stays 81.9% (apartments 80.3 → 80.8, plots 83.9 → 83.3).

## Served prices (price check, Riyadh; Jeddah and NYC identical)

| | before | after |
|---|---|---|
| apartment 30 m² | 510,600 | 508,200 (−0.5%) |
| apartment 150 m² | 1,308,600 | 1,303,950 (−0.4%) |
| plot 600 m² | 3,892,800 | 3,804,600 (−2.3%) |
| plot 2,500 m² | 13,305,000 | 12,905,000 (−3.0%) |
| villa 400 m² | 3,629,200 | 3,629,200 (range 1,627,008–8,095,280 → 1,630,799–8,076,464) |

The plot level falls from +6.1% to +4.0%: with the L-48 scores the plots model needs less upward correction.

## /metrics changes

- `riyadh.deed_medape` 24.25 → 24.27
- `live_accuracy.ranges.riyadh.median_half_width_pct` 87.2 → 88.7
- `live_accuracy.rows` Riyadh deals check: before 24.56 → 23.56, after 22.50 → 22.33; by type apartment
  27.4 → 27.2, plot 22.3 / 20.5 → 21.3 / 20.7

Docs updated on this branch: demo_script (md, tex), defense_qa, technical_report, thaman_paper, charts.html.

## Not included (hub file)

`district_medape` (the result card's typical error per district) lives in `models/riyadh_meta.json`, a hub file.
Its L-48 refit is in `district_medape_l48.json`. The 48 districts move by a few points, for example:
- مطار الملك خالد الدولي 19.85 → 15.72;
- العود 37.17 → 41.41;
- عتيقه 38.68 → 42.71.

Shipping it needs a hub upload of `riyadh_meta.json`, then `HUB_REVISION` + `hub_manifest.py`; L27 fails until then.
This branch leaves the meta as it is, so its deploy needs no hub change.

Also not re-run:
- the monitor baseline (not asked);
- the bootstrap intervals (3-seed means: 24.35 → 24.42 with the L-48 scores, research_notes/riyadh_bisquare_2026-12).
