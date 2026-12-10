#!/bin/bash
# Run one planner on every problem of one model, many searches at once. Each search is its own process
# (run_one.py: one problem, one planner), so a crash or a hang loses one run, and each run's memory is freed.
#
#   bash scripts/run/farm.sh MODEL PLANNER RESULTS_DIR
#   bash scripts/run/farm.sh kinematic denseSparseHysteresisStatic.250_rank results/kinematic
#
# THREADS (default 1): OpenMP threads per search direction, for the successor rollouts (paper_env.h runs one per
# control, pusht_multi one per action). Each slot is pinned with taskset to its own block of THREADS cores (2 x
# THREADS for a bidirectional planner, which runs two search threads; CORES overrides). PARALLEL slots (default:
# nproc / block) take the next pending problem from a shared counter (flock) whenever they finish one. MEM_GB, if
# set, is one run's peak memory: PARALLEL is then also capped at 60% of the available memory. A problem whose
# result exists is skipped, so rerunning resumes. Each run is killed after TIMEOUT seconds (default 3600). PY: the
# Python to use. Example (solaris, 64 cores): THREADS=8 bash farm.sh ... runs 8 searches x 8 cores.
# Memory watchdog (on by default): every 10 s it checks MemAvailable, and below MIN_FREE_GB (default 25) it stops
# this farm's runs and exits with status 3; rerun to resume. MIN_FREE_GB=0 turns it off.
# Logs: RESULTS_DIR/logs/<planner>/<index>.log; progress: RESULTS_DIR/logs/<planner>/done.txt.

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "usage: bash farm.sh MODEL PLANNER RESULTS_DIR" >&2
    exit 1
fi
model=$1
planner=$2
out=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)  # scripts/run: run_one.py, build.py
root=$(cd "$here/../.." && pwd)     # the repo: problems/, configs/
py=${PY:-python3}
ncpu=$(nproc)  # before OMP_NUM_THREADS is set: nproc honours it
threads=${THREADS:-1}
export OMP_NUM_THREADS=$threads PYTHONDONTWRITEBYTECODE=1  # run_one.py passes it on as omp_threads
[[ $planner == bidirectional_* ]] && default_cores=$(( 2 * threads )) || default_cores=$threads
cores_per=${CORES:-$default_cores}
(( cores_per <= ncpu )) || { echo "CORES=$cores_per exceeds the $ncpu cores" >&2; exit 1; }
parallel=${PARALLEL:-$(( ncpu / cores_per ))}
if [[ -n ${MEM_GB:-} ]]; then
    avail_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    cap=$(awk -v a="$avail_gb" -v m="$MEM_GB" 'BEGIN {c = int(0.6 * a / m); print (c < 1 ? 1 : c)}')
    (( parallel <= cap )) || { echo "MEM_GB=$MEM_GB, ${avail_gb} GB available: $cap at a time, not $parallel" >&2; parallel=$cap; }
fi
timeout_s=${TIMEOUT:-3600}
min_free_gb=${MIN_FREE_GB:-25}
logs=$out/logs/$planner
mkdir -p "$logs"

# Build the extension once, before the slots start, so they do not race to compile it.
if [[ $model == pusht* ]]; then  # IGHAStar's own pusht_multi, built by create_planner
    "$py" -c "import json, yaml; from ighastar.scripts.common_utils import create_planner; \
create_planner(yaml.safe_load(open('$root/' + json.load(open('$root/problems/$model.json'))[0]['config'])))" >/dev/null
else
    [[ $planner == baseline_SST ]] && module=sst_module || module=planner_module
    "$py" -c "import sys; sys.path.insert(0, '$here'); import build; build.$module('$model')" >/dev/null
fi

# Problems whose result is not there yet.
pending=$("$py" -c "
import json, os
for i, p in enumerate(json.load(open('$root/problems/$model.json'))):
    d = os.path.splitext(os.path.basename(p['config']))[0]
    if not os.path.exists(f\"$out/{d}/{p['key']}_$planner.pkl\"):
        print(i)")
jobs=($pending)
echo "$(date) $model $planner: ${#jobs[@]} runs, $parallel at a time x $cores_per cores ($threads threads per direction) -> $out" >&2

queue=$logs/queue
echo 0 > "$queue"
next_job() {
    exec 9> "$queue.lock"
    flock 9
    local k
    k=$(cat "$queue")
    echo $(( k + 1 )) > "$queue"
    flock -u 9
    echo "$k"
}
run_slot() {  # slot
    local slot=$1 first last k i
    # Slots beyond nproc / cores_per share core blocks rather than pinning past the last core.
    first=$(( (slot % (ncpu / cores_per)) * cores_per ))
    last=$(( first + cores_per - 1 ))
    while true; do
        k=$(next_job)
        (( k < ${#jobs[@]} )) || return 0
        i=${jobs[$k]}
        if timeout "$timeout_s" taskset -c "$first-$last" "$py" "$here/run_one.py" "$model" "$i" "$planner" "$out" \
            > "$logs/$i.log" 2>&1; then
            echo "$i ok" >> "$logs/done.txt"
        else
            echo "$i FAILED (exit $?, see $logs/$i.log)" >> "$logs/done.txt"
        fi
    done
}
slots=()
for (( s = 0; s < parallel; s++ )); do
    run_slot "$s" &
    slots+=($!)
done
low_memory=$logs/STOPPED_LOW_MEMORY
rm -f "$low_memory"
watchdog=
if (( min_free_gb > 0 )); then
    (
        while sleep 10; do
            avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
            if (( avail < min_free_gb )); then
                echo "$(date) $model $planner: ${avail} GB available, under MIN_FREE_GB=$min_free_gb: stopping" >&2
                touch "$low_memory"
                kill "${slots[@]}" 2>/dev/null || true  # no new runs, then the running ones
                pkill -f -- "run_one.py $model [0-9]+ $planner $out\$" || true
                exit 0
            fi
        done
    ) &
    watchdog=$!
fi
wait "${slots[@]}" || true
[[ -n $watchdog ]] && { kill "$watchdog" 2>/dev/null || true; wait "$watchdog" 2>/dev/null || true; }
failed=$(grep -c FAILED "$logs/done.txt" 2>/dev/null || true); failed=${failed:-0}
if [[ -f $low_memory ]]; then
    echo "$(date) $model $planner: stopped for low memory; rerun to resume" >&2
    exit 3
fi
echo "$(date) $model $planner: done, $failed failed (of ${#jobs[@]})" >&2
