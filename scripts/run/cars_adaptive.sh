#!/bin/bash
# Adaptive IGHA* (cases C1 and C3) on the 200 problems of each car model, for each h_ada of run_one.py (an ighastar
# with Adaptive IGHA*). Results go next to IGHA*'s in results/<model>/.
#
#   PY=python3 [IGHASTAR=/path/to/IGHAStar] bash scripts/run/cars_adaptive.sh [H_ADA ...]   (default: grid grid2 w2 w4)
#
# PY: a Python with torch (default python3). IGHASTAR: an IGHAStar checkout to use instead of the installed ighastar
# (put on PYTHONPATH). THREADS (default 8) and farm.sh's other settings pass through; the memory watchdog is on.
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repo
export PY=${PY:-python3} PYTHONDONTWRITEBYTECODE=1 THREADS=${THREADS:-8}
[[ -n ${IGHASTAR:-} ]] && export PYTHONPATH=$IGHASTAR${PYTHONPATH:+:$PYTHONPATH}
for h in ${@:-grid grid2 w2 w4}; do
  for case in C1 C3; do
    for model in kinematic kinodynamic hovercraft; do
      s=$(date +%s)
      bash scripts/run/farm.sh $model adaptive$case.${h}_denseSparseHysteresisStatic.250_rank results/$model
      echo "$(date +%T) $model adaptive$case.$h: $(( $(date +%s) - s )) s"
    done
  done
done
