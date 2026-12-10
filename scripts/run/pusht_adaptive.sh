#!/bin/bash
# Adaptive IGHA* (h_admissible, h_ada = mj_pusht #26) on the 300 T-swap candidates (an ighastar with Adaptive IGHA*).
# SET: the problem set and its config (problems/SET.json, configs/SET.yml): pusht_swap_adaptive (rho 2, default),
# pusht_swap_adaptive_inf (rho inf, case C1) or pusht_swap_adaptive_first_inf (rho inf, then 2: case C3).
#
#   PY=python3 [IGHASTAR=/path/to/IGHAStar] PUSHT_CHIPMUNK_DIR=/path/to/Chipmunk2D [SET=...] bash scripts/run/pusht_adaptive.sh
#
# PY: a Python with torch (default python3). IGHASTAR: an IGHAStar checkout to use instead of the installed ighastar.
# PUSHT_CHIPMUNK_DIR: the Chipmunk2D sources the Push-T environment builds with. THREADS (default 8) and MEM_GB
# (default 12, one two-T search's peak) pass through to farm.sh; the memory watchdog is on.
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repo
export PY=${PY:-python3} PYTHONDONTWRITEBYTECODE=1 THREADS=${THREADS:-8} MEM_GB=${MEM_GB:-12}
[[ -n ${IGHASTAR:-} ]] && export PYTHONPATH=$IGHASTAR${PYTHONPATH:+:$PYTHONPATH}
SET=${SET:-pusht_swap_adaptive}
# problems/SET.json: the 300 candidates, run with configs/SET.yml (made once)
[[ -f problems/$SET.json ]] || "$PY" -c "
import json
c = json.load(open('problems/pusht_swap_candidates.json'))
for p in c: p['config'] = 'configs/$SET.yml'
json.dump(c, open('problems/$SET.json', 'w'), indent=1)"
s=$(date +%s)
bash scripts/run/farm.sh $SET denseSparseHysteresisStatic.500_rank results/$SET
echo "$(date +%T) $SET Adaptive IGHA*: $(( $(date +%s) - s )) s"
