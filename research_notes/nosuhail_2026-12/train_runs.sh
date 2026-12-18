#!/bin/zsh
# Riyadh without Suhail: 6 seeds x 2 recipes (local candidates only).
set -e
W=~/Desktop/THAMAN/thaman-nosuhail-wt; L=$W/research_notes/nosuhail_2026-12/logs
cd $W
for r in NSa:mojhold NSb:mojext; do
  n=${r%%:*}; f=${r##*:}
  for s in 42 7 2026 1 2 3; do
    DUMP=$([ $s = 42 ] && echo 1 || echo "")
    DUMP_DF=$DUMP SEED=$s EXP=leakfix,typedfill,nosuhail,$f CUTOFF=20261 CAND_DIR=ns_${n}_s$s python training/train_riyadh_stack.py > $L/${n}_s$s.log 2>&1
    echo "$n s$s done $(date +%T)"
  done
done
