# Riyadh apartment CV check (2026-12-21): why is the leak-free CV for apartments 12.1%?

Question: the cvfix ("unseen district") CV gives apartments 12.11% (hybrid, 3 seeds), lower than the apartment
holdout (15.16%) and single deeds (24.6%). Second leak? Read and measure only; models unchanged.

## Findings
1. No same-quarter or future leak. Every apartment `district_type_lag1q_psqm` equals the district's own cell of the
   previous quarter (100% of 1,409 rows that have one), never the same quarter (0%).
2. The cvfix CV is not "unseen district": it hides the district target encodings (L-43) but keeps the district's own
   price history (6 lag features: `district_lag1q/2q_median_psqm`, `district_lag_momentum`,
   `district_type_lag1q/2q_psqm`, `district_lag1q_std_psqm`). Legitimate at serving for a known district, but the
   figure measures "known history, encodings hidden".
3. The training rows are easy: apartment cells are large-sample aggregates (SI 2018-23, REGA 2024-25: median 20 deeds,
   0.6% under 5), so "repeat the district's last price" already scores 7.7% on them (REGA 6.8, SI 8.0). The holdout
   cells are MOJ deed medians (median 8.5 deeds, a quarter at 4 or fewer): the same naive rule scores 16.0% there.
   MOJ 2025 Q4 training apartments (67 rows) score 31.1% in the cvfix CV. Plots are noisier on every source (naive 11.2%).
4. Duplicate cells: 1,151 REGA rows share district x quarter x type (sub-district rows, e.g. "أخرى"); prices differ
   (median spread 13%), same district so same fold: not a leak.

## Measurement: also hide the district's own history (EXP=cvfix,cvfixlag, report only)
Validation rows' lags = city level of the same type and quarter (median of the training-fold districts' own lags).
`research_notes/retrain_2026-12/scripts/18_cvfixlag_hybrid.sh`, 3 seeds.

| Riyadh, MedAPE % (3-seed mean) | own history kept (cvfix) | no own history (cvfix + lag) |
|---|---|---|
| hybrid, all | 17.42 (R² 0.61) | 30.56 (R² 0.38) |
| v18, all | 17.63 | 31.13 |
| apartments | 12.11 | 25.75 |
| plots | 29.43 | 37.04 |
| villas | 15.77 | 29.53 |

## Effect on reported numbers
- Holdout (215 MOJ cells) and single-deed numbers: unaffected (time split; lags from earlier quarters, as served).
- The site / README "CV, unseen district 17.4% (v18 17.6%)" is mislabelled: it is a district with known price history.
  A district with no price history of its own: 30.6% (hybrid) / 31.1% (v18).
