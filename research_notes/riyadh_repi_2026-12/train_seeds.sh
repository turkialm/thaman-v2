#!/bin/bash
# v18 recipe (CLAUDE.md: v17 EXP=leakfix,typedfill,mojext + reifix,typedtmpl; CUTOFF 20261), seeds for L-11
cd "$(dirname "$0")/../.."
for s in 42 7 2026; do
  EXP=leakfix,typedfill,mojext,reifix,typedtmpl CUTOFF=20261 SEED=$s MODEL_VERSION=riyadh_v18 CAND_DIR=repi_v18_s$s \
    python -W ignore training/train_riyadh_stack.py > research_notes/riyadh_repi_2026-12/train_s$s.log 2>&1
  echo "seed $s exit $?"
done
