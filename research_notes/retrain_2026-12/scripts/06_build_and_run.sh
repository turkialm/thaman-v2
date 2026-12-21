#!/usr/bin/env bash
# 06_build_and_run.sh: run from the repo root on the Mac after 00_prepare_mac.sh.
# Builds the time-adjusted feature table, proves there is no leakage, then trains 3 configs x 3 seeds
# on the identical 2026 holdout (CUTOFF=20261, the same 978 out-of-time cells as v14).
set -euo pipefail
RT="${RT:-research_notes/retrain_2026-12}"
S="$RT/scripts"; W="$RT/work"; mkdir -p "$W"
python "$S/01_build_deals.py" --repo . --out "$W/deals.csv.gz"
python "$S/02_type_labeller.py" --deals "$W/deals.csv.gz" --rega "$RT/data/rega_sales_district_type" --out "$W/deals_typed.csv.gz" | tee "$W/labeller_report.txt"
python "$S/03_time_index.py" --deals "$W/deals_typed.csv.gz" --rega "$RT/data/rega_sales_district_type" \
       --cells "$W/cells.csv.gz" --index "$W/time_index.csv" --offset-until 20261 | tee "$W/index_report.txt"
python "$S/04_time_adjusted_features.py" --cells "$W/cells.csv.gz" --index "$W/time_index.csv" --q-from 20201 --q-to 20271 --out "$W/timeadj_features.csv"
python "$S/07_check_leakage.py" --cells "$W/cells.csv.gz" --index "$W/time_index.csv" --features "$W/timeadj_features.csv" \
       --quarters 20234 20244 20252 20254 20261 20262 20263 20264      # exits non-zero on any leak
export TIMEADJ_CSV="$PWD/$W/timeadj_features.csv" CUTOFF=20261
python scripts/experiments/riyadh_experiments.py \
  "leakfix,typedfill" \
  "leakfix,typedfill,timeadj" \
  "leakfix,typedfill,timeadj,timeadjfill" | tee "$W/experiments_report.txt"
