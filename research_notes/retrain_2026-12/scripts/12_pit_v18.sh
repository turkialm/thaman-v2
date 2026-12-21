#!/bin/bash
# Point-in-time scores of the MOJ open deeds through the app, per candidate (raw model: size adjustment refit in 13).
cd "$(dirname "$0")/../../.."
RT=research_notes/retrain_2026-12; W=$RT/work_v18
export TIMEADJ_CSV="$PWD/$W/timeadj_features.csv"
for run in "$@"; do            # e.g. base:repi_v18_s42  A:ta18_A_s42  B:ta18_B_s42
  name=${run%%:*}; cd_=${run#*:}; s=${cd_##*_s}
  extra=""; [ "$name" = B ] && extra="STALE3=1"
  env $extra PIT_STACK=models/candidates/$cd_ python -W ignore $RT/scripts/08_score_pit_timeadj.py $W/pit/${name}_s$s.csv > $W/pit/${name}_s$s.log 2>&1
  echo "$name s$s exit $? $(tail -1 $W/pit/${name}_s$s.log)"
done
