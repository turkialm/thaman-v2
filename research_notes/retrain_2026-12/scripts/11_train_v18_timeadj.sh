#!/bin/bash
# v18 recipe + time-adjusted district price (open data only: MOJ deeds + REGA), 3 seeds (L-11).
# A = + timeadj features; B = + timeadj, lag swapped for the time-adjusted price where the cell is >= 3 quarters old.
cd "$(dirname "$0")/../../.."
RT=research_notes/retrain_2026-12
export TIMEADJ_CSV="$PWD/$RT/work_v18/timeadj_features.csv" CUTOFF=20261 DUMP_DF=1
V18=leakfix,typedfill,mojext,reifix,typedtmpl
for s in 42 7 2026; do
  for c in A B; do
    [ $c = A ] && E=$V18,timeadj || E=$V18,timeadj,timeadjstale3
    EXP=$E SEED=$s MODEL_VERSION=riyadh_v18_ta$c CAND_DIR=ta18_${c}_s$s \
      python -W ignore training/train_riyadh_stack.py > $RT/logs_v18/${c}_s$s.log 2>&1
    echo "$c seed $s exit $? $(grep -h 'Hold R' $RT/logs_v18/${c}_s$s.log | tail -1)"
  done
done
