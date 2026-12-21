#!/bin/bash
# v18 recipe + time-adjusted district price for residential plots only (EXP=timeadjplots; apartments, villas,
# buildings keep v18 behaviour), open data only (MOJ deeds + REGA), 3 seeds (L-11). Leakage check, train,
# point-in-time deed scores; evaluate with 15_eval_v18_ta_plots.py.
set -e
cd "$(dirname "$0")/../../.."
RT=research_notes/retrain_2026-12; W=$RT/work_v18
export TIMEADJ_CSV="$PWD/$W/timeadj_features.csv"
python $RT/scripts/07_check_leakage.py --cells $W/cells.csv.gz --index $W/time_index.csv \
    --features $W/timeadj_features.csv --quarters 20234 20244 20252 20254 20261 20262 20263 20264 > $W/leakage_report_plots.txt
tail -1 $W/leakage_report_plots.txt | grep -q "no leakage" || { echo "leakage check failed"; exit 1; }
V18=leakfix,typedfill,mojext,reifix,typedtmpl
for s in 42 7 2026; do
  CUTOFF=20261 DUMP_DF=1 EXP=$V18,timeadj,timeadjplots SEED=$s MODEL_VERSION=riyadh_v18_taP CAND_DIR=ta18_P_s$s \
    python -W ignore training/train_riyadh_stack.py > $RT/logs_v18/P_s$s.log 2>&1
  echo "P seed $s train exit $? $(grep -h 'Hold R' $RT/logs_v18/P_s$s.log | tail -1)"
  PLOTS_ONLY=1 PIT_STACK=models/candidates/ta18_P_s$s python -W ignore $RT/scripts/08_score_pit_timeadj.py \
    $W/pit/P_s$s.csv > $W/pit/P_s$s.log 2>&1
  echo "P seed $s pit exit $? $(tail -1 $W/pit/P_s$s.log)"
done
