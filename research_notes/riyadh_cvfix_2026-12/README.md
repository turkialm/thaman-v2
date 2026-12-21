# Riyadh cross-validation fix (L-43), 2026-12-21

Problem: v18's OOF (8.73%, R² 0.92) leaked each validation district's own price through district target statistics
computed once on the whole work set (district_encoded correlates 0.95 with the district's mean log price).

Fix: `EXP=cvfix` (training/train_riyadh_stack.py). Each fold model also predicts its validation rows with
training-fold stats (as a district absent from the work set). Report only; the meta-learner and the model are unchanged.

| seed | leaky OOF MedAPE / R² | honest OOF MedAPE / R² | holdout (unchanged) |
|---|---|---|---|
| 42 | 8.73 / 0.9223 | 17.59 / 0.6067 | 15.61 |
| 7 | 8.82 / 0.9218 | 17.79 / 0.6063 | 14.73 |
| 2026 | 8.71 / 0.9219 | 17.51 / 0.5935 | 16.56 |
| mean | 8.75 / 0.922 | **17.63 / 0.602** | 15.63 |

Holdout predictions are identical to repi_v18_s* on every seed (max diff 0.0).
Rejected variant: feeding the honest OOF to the Ridge meta-learner: holdout 31.77 / 37.99 / 39.55% (the final
models see real district stats, the meta weights were fitted without them).

Run: `bash research_notes/riyadh_cvfix_2026-12/train_seeds.sh` (candidates models/candidates/cvfix_v18_s*).
Not changed: the live models/riyadh_meta.json and the API still report the leaky oof_r2 / oof_medape_pct until the
next retrain. Thesis files (docs/*.tex, demo_script.md, RESEARCH_2026-12.md) still quote older leaky OOFs.
