#!/bin/bash
# No-history CV of the plots model with the time-adjusted price hidden too (L-44; v18 has no ta_* columns, so its
# cvlag_v18_s* runs from 18_cvfixlag_hybrid.sh stand). Combine with 20_cv_nohistory_hybrid.py.
cd "$(dirname "$0")/../../.."
RT=research_notes/retrain_2026-12
export TIMEADJ_CSV="$PWD/$RT/work_v18/timeadj_features.csv" CUTOFF=20261
V18=leakfix,typedfill,mojext,reifix,typedtmpl
for s in 42 7 2026; do
  EXP=$V18,timeadj,timeadjplots,cvfix,cvfixlag SEED=$s MODEL_VERSION=riyadh_v18_taP CAND_DIR=cvlagta_P_s$s \
    python -W ignore training/train_riyadh_stack.py > $RT/logs_v18/cvlagta_P_s$s.log 2>&1
  echo "P s$s exit $? $(grep -h 'OOF honest' $RT/logs_v18/cvlagta_P_s$s.log)"
done
