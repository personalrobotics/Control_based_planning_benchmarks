# ighastar_benchmark

Benchmarks IGHA\*, Bi-IGHA\* and SST on the bidirectional-benchmark problems of the IGHA\* paper (kinematic car,
kinodynamic car and hovercraft; 200 problems each), with the C++ planners: `ighastar`'s search, used as a dependency,
and OMPL's SST. It also holds the Push-T problem sets and the Adaptive IGHA\* experiments. The physics
and environments live here; `ighastar` is only read.

## Running the car benchmark

One command runs IGHA\*, Bi-IGHA\* and SST on every problem of each model, then makes the plots:

```sh
# PY: a Python with torch and ighastar (importable, or on PYTHONPATH). OMPL_ROOT: an OMPL install for SST, built with
# the same C++ ABI as that torch (pip torch >= 2: the new ABI, OMPL's default build; conda torch 1.13: the old ABI,
# build OMPL and Boost with -D_GLIBCXX_USE_CXX11_ABI=0). Without OMPL_ROOT, SST is skipped.
PY=python3 OMPL_ROOT=/path/to/ompl/install bash scripts/run/run_bench.sh              # kinematic, kinodynamic, hovercraft
PY=python3 OMPL_ROOT=/path/to/ompl/install bash scripts/run/run_bench.sh hovercraft   # or some of them
```

- **What it runs:** for each model, `farm.sh` with IGHA\* (hysteresis 250), Bi-IGHA\* (hysteresis 250, deterministic)
  and SST, then `plot_overlay.py`: success rate and cost vs expansions with the three planners per model, in
  `plots/overlay/<model>/`. `PLOTS=0` skips the plots.
- **Parallelism:** every search is its own process. IGHA\* and Bi-IGHA\* use `THREADS` OpenMP threads per search
  direction for the rollouts (default 8 on a machine with 64 or more cores, else 1); a farm runs `nproc / cores`
  searches at a time, each pinned to its own cores. SST is single-threaded, one search per core.
- **Memory watchdog (on by default):** each farm checks `MemAvailable` every 10 s and stops its runs when it falls
  below `MIN_FREE_GB` (default 25 GB); `run_bench.sh` then stops too, with exit status 3. `MIN_FREE_GB=0` turns it
  off. `MEM_GB` (one search's peak memory) also caps the searches at once at 60% of the available memory.
- **Resuming:** a result that exists is skipped, so rerunning continues where a stopped run left off. `TIMEOUT`
  (default 3600 s) kills a single search.
- **Results:** `results/<model>/<config>/<problem>_<planner>.pkl`: the best cost after every expansion, and the
  first-solution and total expansion counts.
  Logs: `results/<model>/logs/<planner>/`.

On a 64-core machine (8 searches x 8 threads), IGHA\* and Bi-IGHA\* take a few minutes per model; SST longer.

The parts, one at a time:

```sh
THREADS=8 PY=python3 bash scripts/run/farm.sh kinematic denseSparseHysteresisStatic.250_rank results/kinematic
OMPL_ROOT=/path/to/ompl PY=python3 bash scripts/run/farm.sh kinematic baseline_SST results/kinematic
python3 scripts/plotting/plot_overlay.py --models kinematic
```

## Layout

Every script finds the repo from its own location, so run them from anywhere.

| Path | What it holds |
|---|---|
| `problems/`, `maps/`, `configs/` | The problems (`problems/<set>.json`), the car maps, and the Push-T planner configs. |
| `envs/paper_env.h` | The IGHA\* environment for the car models: the kinematic, kinodynamic and hovercraft rollouts, with the velocity limits as constraints; hashing, goal test, heuristic and near-meet; the optional adaptive heuristic (`h_ada`). |
| `src/sst.cpp`, `src/sst_pusht.cpp` | SST with OMPL's C++ API, on the car dynamics and on Push-T. |
| `scripts/run/` | Running searches. `run_bench.sh`: the car benchmark (IGHA\*, Bi-IGHA\*, SST) and its plots. `farm.sh`: one planner on every problem of a set, one process per search, pinned to cores, resumable, with the memory watchdog. `run_one.py`: one search, one result pickle. `build.py`: compiles the planners against the environments. `sst_run.py`: the SST solve loop. `cars_adaptive.sh`, `pusht_adaptive.sh`: Adaptive IGHA\* on the cars and on Swap-T. |
| `scripts/plotting/` | Figures and tables. `stats.py`: the statistics (95% confidence intervals, and the cost shown once the success rate is above 50%). `bench_plots.py`: shared plotting. `plot_overlay.py`: the three planners per car model. `plot_cars_adaptive.py`, `plot_pusht_swap_adaptive.py`, `plot_paper_row.py`: Adaptive IGHA\* figures. `cars_adaptive_compare.py`, `swap_adaptive_compare.py`: Adaptive IGHA\* tables. |
| `scripts/utils/` | Making problem sets and checks. `export_problems.py`: how `problems/` and `maps/` (committed) were made. `export_pusht_hard.py`, `gen_pusht_swap.py`: the Push-T sets. `admissibility_check.py`: a Push-T heuristic's admissibility and consistency on farmed search trees. |
| `results/`, `plots/` | Outputs (not in git). |

## Notes

- **Physics.** The kinodynamic and hovercraft rollouts treat the velocity limits as constraints: an edge whose twist
  leaves `[min_vel, max_vel]` (or `|omega| > max_omega`, hovercraft) at any step is invalid. Unlike a clamp, this is
  time reversible, which Bi-IGHA\*'s backward search needs. The kinematic model sets its speed from the control.
- **IGHA\*'s goal cost.** `ighastar` records a goal at its `g + h` (ighastar PR #68 and later): `h`, an admissible
  lower bound on the cost from the goal region to the goal itself, takes the place of the near-meet distance the
  original IGHA\* added. An older `ighastar` records `g` and gives lower IGHA\* costs.
- **Unsolved cost.** The C++ search's best cost is 1e5 until it has a solution, and the plotting code counts any
  cost below 1e8 as solved, so `run_one.py` writes 1e9 instead.
- **SST:**
  - each chunk of N·K planner iterations counts as N = 100 expansions, even with no propagation;
  - each chunk runs N·K − 1 planner iterations;
  - the kinematic objective is the Reeds–Shepp arc length per motion, with no cost-to-go heuristic;
  - validity uses the scaled yaw (yaw × 2/π).

  SST is randomized; each run is seeded with the problem index + 1.
- **Bi-IGHA\*** runs in the default deterministic mode, with the near-meet anchor cell equal to the problem
  resolution.

## TODO

- **A time-reversibility check before benching Bi-IGHA\*.** Bi-IGHA\*'s backward search runs the dynamics with
  negative time, so it is only valid on time-reversible dynamics. Nothing checks this today: `farm.sh` and
  `run_bench.sh` will bench Bi-IGHA\* on any model they are given. Push-T (Chipmunk contacts, friction, the force-capped
  pusher joint) is not time reversible, so Bi-IGHA\* must not be run on it. Wanted: a check that refuses Bi-IGHA\* on
  a model that fails it. One idea: from sampled valid states, roll each control forward one edge, then backward with
  the same control and negative time, and require the start state back within a tolerance (and validity to agree
  both ways). Until then, keep Bi-IGHA\* to the car models, whose limits are constraints rather than clamps.
