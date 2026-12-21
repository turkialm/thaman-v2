#!/usr/bin/env bash
# 00_prepare_mac.sh: run from the repo root on the Mac (~/Desktop/THAMAN/thaman-app).
# Makes the local branch, applies the trainer patch, and builds the repo's deal table if missing.
# Touches nothing on GitHub: no push, no merge, nothing to Hugging Face, NYC untouched.
set -euo pipefail
RT="${RT:-research_notes/retrain_2026-12}"            # where these files were copied in the repo
git diff --quiet || { echo "working tree has uncommitted changes: stop and ask Turki"; exit 1; }
git switch -c retrain-2026-12-timeadj 2>/dev/null || git switch retrain-2026-12-timeadj
git apply --check "$RT/patch/05_trainer_timeadj.patch" && git apply "$RT/patch/05_trainer_timeadj.patch"
python -m py_compile training/train_riyadh_stack.py
[ -f data/processed/riyadh_deals_2020_2026.csv ] || python scripts/data_riyadh/build_riyadh_deals.py
python -c "import lightgbm, sklearn, pandas; print('python deps ok')"
echo "ready: branch $(git branch --show-current)"
