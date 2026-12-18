# Per-type valuation methods on legal data only (2026-12-18)

Rerun of the data plan's TYPE_METHODS.md (v14 data, 17 Dec, rewritten commit 305e747) with no Suhail, Haraj,
Bayut, Aqar, SA_Aqar or xMap input: cells from the no-Suhail NSb table (REGA + MOJ), deals = MOJ open files read
directly (own type in 2023 Q1-Q3, else area rule), district building age from GHSL (was SA_Aqar listing age).
Base = NSb, same seed; v16 live for reference. Script `type_methods_legal.py`, results `type_methods_idx{0,1}.*`.
Each method prices its own type only; no data -> NSb price. Without the city index (idx0) is better.

MedAPE %, 6 seeds (diff vs NSb on the same seed, all 6 seeds agree unless noted):
| Type | Check | v16 | NSb | Method |
|---|---|---|---|---|
| Apartments | Gate 1 legal (112 MOJ 2026 cells) | 18.63 | 16.99 | **14.59** |
| | Gate 2 (4,024 deeds) | 23.41 | 23.11 | **22.55** |
| | Q2-2026 (577) | 26.09 | 26.51 | **22.30** |
| Plots | Gate 1 legal (103 cells) | 23.43 | 19.07 | **14.22** |
| (MOJ plot_or_villa in deed checks) | Gate 2 (4,123) | 28.73 | **26.86** | 29.80 |
| | Q2-2026 (470) | 30.39 | 26.67 | **24.92** |
| Villas | REGA villa check (90 / 81 districts) | **16.9** | 17.6 | 20.4 |

- Gate 1 legal targets are MOJ cell medians and the standard price is built from earlier MOJ cell medians: same
  source, which flatters the methods there.
- MOJ deeds since 2025 carry no type: the plot method also prices villas in Gate 2 / Q2 (area >= 250 m2).
- Villas can only be checked on REGA district figures; no legal deed-level villa labels after 2023 Q3.

Verdict: apartments method beats NSb and v16 on all three checks (worth a follow-up); plots mixed (Gate 2 worse);
villas worse. Nothing adopted.
