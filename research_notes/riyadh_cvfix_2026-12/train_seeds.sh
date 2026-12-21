#!/bin/bash
# v18 recipe + cvfix (in-fold district target features for the CV validation rows), 3 seeds (L-11).
cd "$(dirname "$0")/../.."
for s in 42 7 2026; do
  EXP=leakfix,typedfill,mojext,reifix,typedtmpl,cvfix CUTOFF=20261 SEED=$s MODEL_VERSION=riyadh_v18_cvfix CAND_DIR=cvfix_v18_s$s \
    python -W ignore training/train_riyadh_stack.py > research_notes/riyadh_cvfix_2026-12/train_s$s.log 2>&1
  echo "seed $s exit $? $(grep -h 'OOF (ensemble\|OOF meta\|Hold R' research_notes/riyadh_cvfix_2026-12/train_s$s.log | tr '\n' ' ')"
done
