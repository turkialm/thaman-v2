#!/bin/bash
# Unseen-district CV that also hides the district's own price history (EXP=cvfix,cvfixlag; report only).
# per-row honest OOF dumped (oof_preds_riyadh.csv y_pred_honest_psqm); combine with 17_cv_hybrid.py.
cd "$(dirname "$0")/../../.."
RT=research_notes/retrain_2026-12
export TIMEADJ_CSV="$PWD/$RT/work_v18/timeadj_features.csv" CUTOFF=20261
V18=leakfix,typedfill,mojext,reifix,typedtmpl
for s in 42 7 2026; do
  EXP=$V18,cvfix,cvfixlag SEED=$s MODEL_VERSION=riyadh_v18 CAND_DIR=cvlag_v18_s$s \
    python -W ignore training/train_riyadh_stack.py > $RT/logs_v18/cvlag_v18_s$s.log 2>&1
  echo "v18 s$s exit $? $(grep -h 'OOF honest' $RT/logs_v18/cvlag_v18_s$s.log)"
  EXP=$V18,timeadj,timeadjplots,cvfix,cvfixlag SEED=$s MODEL_VERSION=riyadh_v18_taP CAND_DIR=cvlag_P_s$s \
    python -W ignore training/train_riyadh_stack.py > $RT/logs_v18/cvlag_P_s$s.log 2>&1
  echo "P s$s exit $? $(grep -h 'OOF honest' $RT/logs_v18/cvlag_P_s$s.log)"
done
