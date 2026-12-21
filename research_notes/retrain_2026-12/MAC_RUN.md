# What the Mac session runs (Turki starts it; Mac awake)

Rules for the session: local branch only. No push, no merge to main, nothing to Hugging Face, never force-push,
NYC untouched, production model files untouched. If anything fails, stop and report; don't improvise fixes to production code.

1. In `~/Desktop/THAMAN/thaman-app`: `git fetch origin retrain-2026-12-data && git switch retrain-2026-12-data`
   (the files are in `research_notes/retrain_2026-12/`; the branch has new files only, nothing in training/ or models/ changed).
2. `bash research_notes/retrain_2026-12/scripts/00_prepare_mac.sh`. This creates the branch `retrain-2026-12-timeadj`
   from it and applies the trainer patch there. That branch stays on the Mac: don't push it.
3. `bash research_notes/retrain_2026-12/scripts/06_build_and_run.sh`. It builds the features, runs the leakage check
   (stop if it fails), then trains 3 configs × 3 seeds. This is the long step.
4. `python scripts/experiments/riyadh_experiments.py --report`. Apply Gate 1 from RETRAIN_PLAN.md.
5. Score the best passing candidate (`models/candidates/exp_leakfix+typedfill+timeadj..._s42/`) on the 8,147 MOJ deeds with
   `~/Desktop/THAMAN/moj_scoring/` and `fix_test/` (same split as `fix_test/summary.txt`). Apply Gate 2.
6. Report back:
   - the report table
   - `work/labeller_report.txt`
   - the year-on-year lines of `work/index_report.txt`
   - the Gate 2 numbers: overall, stale, and correctly typed
   - the decision
   Leave the candidate in `models/candidates/`. Commit only on the local branch.
