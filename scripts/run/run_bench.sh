#!/bin/bash
# The whole car benchmark: IGHA*, Bi-IGHA* and SST on every problem of each model, then the plots.
#
#   bash scripts/run/run_bench.sh [MODEL ...]        (default: kinematic kinodynamic hovercraft)
#
# Environment:
#   PY          Python with torch and ighastar, for IGHA* and Bi-IGHA* (default python3)
#   OMPL_ROOT   an OMPL install, for SST (unset: SST is skipped). Its C++ ABI must match SST_PY's torch.
#   SST_PY      Python for SST (default $PY)
#   THREADS     OpenMP threads per IGHA* / Bi-IGHA* search direction (default 8 on 64 or more cores, else 1);
#               SST is single-threaded and always runs one search per core.
#   PLOTS=0     skip the plots
#   farm.sh's TIMEOUT, MEM_GB and MIN_FREE_GB pass through. The memory watchdog is on by default (MIN_FREE_GB 25):
#   it stops a farm when the machine runs low, and this script then stops too. Rerun to resume: finished results
#   are kept and skipped.
# Results: results/<model>/<config>/<problem>_<planner>.pkl. Plots: plots/overlay/ (the three planners per model).
set -euo pipefail
cd "$(dirname "$0")/../.."  # the repo
if (( $# )); then models=("$@"); else models=(kinematic kinodynamic hovercraft); fi
PY=${PY:-python3}
ncpu=$(nproc)
threads=${THREADS:-$(( ncpu >= 64 ? 8 : 1 ))}
status=0

farm() {  # model planner threads python
    local s=0
    THREADS=$3 PY=$4 bash scripts/run/farm.sh "$1" "$2" "results/$1" || s=$?
    if (( s == 3 )); then
        echo "run_bench.sh: stopped for low memory; rerun to resume" >&2
        exit 3
    fi
    (( s == 0 )) || status=$s
}

for model in "${models[@]}"; do
    farm "$model" denseSparseHysteresisStatic.250_rank "$threads" "$PY"
    farm "$model" bidirectional_denseSparseHysteresisStatic.250_rank "$threads" "$PY"
    if [[ -n ${OMPL_ROOT:-} ]]; then
        farm "$model" baseline_SST 1 "${SST_PY:-$PY}"
    else
        echo "OMPL_ROOT is not set: SST skipped for $model" >&2
    fi
done

if [[ ${PLOTS:-1} != 0 ]]; then
    "$PY" scripts/plotting/plot_overlay.py --models "${models[@]}" || { echo "plot_overlay.py failed" >&2; status=1; }
fi
exit $status
