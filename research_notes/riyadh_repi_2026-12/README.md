# Riyadh: GASTAT index for aging deed lags (2026-12-19, local research)

Riyadh's open deed lags end 2026 Q2 (MOJ moved Riyadh to the Real Estate Registry). From 2027 Q1 every request is
≥ 2 quarters past its lags. GASTAT keeps publishing its Real Estate Price Index: `REPI_2026_Q3.xlsx`, with a
Riyadh-region series and national type series for 2021 Q1 – 2026 Q3. Its national residential series equals the
served `rei_clean` exactly.

## Test
- **Script:** `stale_index_eval.py`.
- **Deeds:** the unseen 2026 Q1–Q2 MOJ deeds (2,901 resolve to their district).
- **Point in time:** each quarter q is scored with the lag map and the stack district lookup rebuilt as of q−k (L-12).
- **Model:** raw (size adjustment off).
- **Seeds:** v18 recipe on seeds 42, 7 and 2026 (`train_seeds.sh`). Seed 42 reproduces the shipped v18 exactly (holdout 15.61%, OOF 8.73%, 7,303 rows; same predictions).

## Results: MedAPE %, mean of 3 seeds, Riyadh, all 2,901 deeds

| lags behind (k) | as served | + Riyadh index roll-forward | + national type index | REI feature refreshed |
|---|---|---|---|---|
| 1 (normal) | 24.15 | 24.15 | 24.15 | 24.15 |
| 2 | 25.77 | **25.67** | 25.79 | 26.32 |
| 3 | 26.94 | **26.60** | 26.80 | 27.90 |

**Aging cost:** +1.6 points at k = 2 and +2.8 points at k = 3. Stale scores run high: median bias +5.1% at k = 3.

**Riyadh-region roll-forward** (price × index(q−1) / index(lag quarter)):
- Better on every seed for all deeds and for single deeds, at k = 2 and k = 3.
- Apartments better on every seed (k = 3: −0.29 to −0.66 points). Plots mixed (seed 42 −0.10 to −0.12, the others better).
- Bias at k = 3: +5.1% → +3.9%.
- Passes L-11, but it recovers only about 1/8 of the aging cost.
- The index barely moved in the test window (factors 0.987–1.000), so the evidence is weak.

**National type index:** no consistent gain.

**Refreshing the REI feature to the latest GASTAT quarter makes things worse** (+0.55 at k = 2, +0.96 at k = 3, on every k). A fresh REI next to stale lags is a mix the model never saw. **Do not extend `rei_clean` without fresh lags.**

## Today
- Factor = index(2026 Q3) / index(2026 Q2) = 115.96 / 115.98 = 0.9998, so the roll-forward would change nothing today.
- It starts to matter when GASTAT publishes 2026 Q4 (around Feb 2027) and later quarters.
