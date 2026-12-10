"""One search: one exported problem, one planner. Writes one result pickle.

    python run_one.py MODEL INDEX PLANNER RESULTS_DIR
MODEL is kinematic or kinodynamic, INDEX the problem's position in problems/MODEL.json. PLANNER is a variant
name:
    denseSparseHysteresisStatic.250_rank                IGHA*, hysteresis 250
    bidirectional_denseSparseHysteresisStatic.250_rank  Bi-IGHA* (deterministic mode), hysteresis 250
    baseline_SST                                        SST (OMPL C++, sst.cpp; needs OMPL_ROOT), seeded by INDEX
The pickle goes to RESULTS_DIR/<config>/<key>_<PLANNER>.pkl, <config> being the problem's configuration, so the
plotting code (scripts/plotting) can read the folder.
"""
import json
import math
import os
import pickle
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the repo: problems/, maps/, configs/
sys.path.insert(0, HERE)
import build  # noqa: E402

UNSOLVED = 1e9   # the plotting code counts a cost below 1e8 as a solution
C_UNSOLVED = 1e4  # the C++ search's best cost is 1e5 until it has a solution
IGHA = re.compile(r"^(bidirectional_)?denseSparseHysteresisStatic\.(\d+)_rank$")
# Adaptive IGHA* on the cars: adaptive<CASE>.<H_ADA>_denseSparseHysteresisStatic.<h>_rank, one-way. CASE is the
# tex's rho case, H_ADA paper_env.h's h_ada (grid: obstacle-aware cost-to-go on a free-cell grid; w: weighted h).
ADAPTIVE = re.compile(r"^adaptive(C\d)\.([a-z0-9]+)_denseSparseHysteresisStatic\.(\d+)_rank$")
CASES = {"C1": {"rho": math.inf}, "C3": {"rho_first": math.inf, "rho": 2.0}}
H_ADA = {"w2": {"type": "weighted", "weight": 2.0}, "w4": {"type": "weighted", "weight": 4.0},
         "grid": {"type": "grid", "weight": 1.0}, "grid2": {"type": "grid", "weight": 2.0},
         "grid3": {"type": "grid", "weight": 3.0}, "grid4": {"type": "grid", "weight": 4.0}}


def main():
    model, index, planner_name, results_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    problem = json.load(open(os.path.join(ROOT, "problems", f"{model}.json")))[index]
    out_dir = os.path.join(results_dir, os.path.splitext(os.path.basename(problem["config"]))[0])
    out_file = os.path.join(out_dir, f"{problem['key']}_{planner_name}.pkl")
    if os.path.exists(out_file):
        print(f"{out_file}: exists, skipped")
        return
    if model.startswith("pusht"):
        return run_pusht(model, index, problem, planner_name, out_dir, out_file)
    world = torch.from_numpy(np.load(os.path.join(ROOT, "maps", model, problem["map"] + ".npz"))["bitmap"])
    if planner_name == "baseline_SST":
        return run_sst(model, index, problem, world, out_dir, out_file)
    m, a = IGHA.match(planner_name), ADAPTIVE.match(planner_name)
    if m is None and (a is None or a.group(1) not in CASES or a.group(2) not in H_ADA):
        raise SystemExit(f"unknown planner {planner_name}")
    bidirectional = m is not None and m.group(1) is not None
    hysteresis = int(m.group(2) if m else a.group(3))

    start = torch.tensor(np.array(problem["start"], dtype=np.float32))
    goal = torch.tensor(np.array(problem["goal"], dtype=np.float32))
    # anchor_resolution = resolution (no anchor divider).
    # rollouts on OMP_NUM_THREADS threads per search direction (farm.sh THREADS); the result does not depend on it
    config = build.planner_config(problem, problem["search_res"], problem["resolution"],
                                  omp_threads=int(os.environ.get("OMP_NUM_THREADS", "1")))
    # IGHA*'s goal cost is g + near-meet distance to the goal; Bi-IGHA*'s needs no change (paper_env.h).
    config["experiment_info_default"]["goal_cost_includes_near_meet"] = (
        not bidirectional and os.environ.get("GOAL_COST_NEAR_MEET", "1") == "1")  # 0: diagnosis only
    if a:
        config["experiment_info_default"].update(adaptive=CASES[a.group(1)], h_ada=H_ADA[a.group(2)])
    module = build.planner_module(model)
    planner = module.BiIGHAStar(config, False) if bidirectional else module.IGHAStar(config, False)

    t0 = time.perf_counter()
    planner.search(start, goal, world.contiguous().float(), int(problem["max_expansions"]), hysteresis, False)
    wall = time.perf_counter() - t0
    profile = planner.get_profiler_info()
    costs = np.array(profile[9], dtype=np.float64)  # best cost after every expansion
    costs[costs >= C_UNSOLVED] = UNSOLVED
    solved = np.nonzero(costs < UNSOLVED)[0]
    # the fields the plotting code reads, plus a few for checking
    result = {
        "cost_v_expansion_list": costs.tolist(),
        "path_cost_list": [float(c) for c in np.unique(costs[solved])[::-1]],
        "expansion_list": [int(e) for e in profile[8]],
        "expansion_counter": int(profile[7]),
        "first_solution_expansion": int(solved[0]) if len(solved) else None,
        "wall_time_s": wall,
        "planner": planner_name, "hysteresis": hysteresis, "anchor_resolution": problem["resolution"],
    }
    save(result, out_dir, out_file)
    best = costs[solved].min() if len(solved) else None
    print(f"{out_file}: best cost {best}, first solution at {result['first_solution_expansion']}, "
          f"{result['expansion_counter']} expansions, {wall:.2f} s")


def run_pusht(model, index, problem, planner_name, out_dir, out_file):
    """Push-T (pusht_single, pusht_swap*): IGHAStar's own Chipmunk pusht_multi through create_planner, on a closed
    board with no interior walls. Push-T has no backward dynamics, so IGHA* only."""
    import yaml
    from ighastar.scripts.common_utils import create_planner

    cfg = yaml.safe_load(open(os.path.join(ROOT, problem["config"])))
    if planner_name == "baseline_SST":
        import sst_run

        ni = cfg["experiment_info_default"]["node_info"]
        agents = 2 if ni["node_type"] == "pusht_multi_2a" else 1
        cpp = build.pusht_sst_module(agents, int(ni["num_tees"])).SST(cfg, problem["start"], problem["goal"], index + 1)
        run = sst_run.SSTRun(cpp)
        t0 = time.perf_counter()
        run.run(max_expansion=int(problem["max_expansions"]))
        wall = time.perf_counter() - t0
        costs = np.array(run.cost_v_expansion_list, dtype=np.float64)
        solved = np.nonzero(costs < UNSOLVED / 10)[0]
        save({"cost_v_expansion_list": run.cost_v_expansion_list, "path_cost_list": run.path_cost_list,
              "expansion_list": run.expansion_list, "expansion_counter": run.expansion_counter,
              "dynamics_calls": run.dynamics_call_count,
              "first_solution_expansion": int(solved[0]) if len(solved) else None, "wall_time_s": wall,
              "planner": "baseline_SST", "seed": index + 1}, out_dir, out_file)
        best = costs[solved].min() if len(solved) else None
        print(f"{out_file}: best cost {best}, first solution at {solved[0] if len(solved) else None}, "
              f"{run.expansion_counter} expansions, {wall:.2f} s")
        return
    m = IGHA.match(planner_name)
    if m is None or m.group(1):
        raise SystemExit(f"{planner_name}: Push-T runs IGHA* (denseSparseHysteresisStatic.<h>_rank) or baseline_SST")
    hysteresis = int(m.group(2))
    planner = create_planner(cfg, bidirectional=False)
    start, goal = torch.tensor(problem["start"], dtype=torch.float32), torch.tensor(problem["goal"], dtype=torch.float32)
    t0 = time.perf_counter()
    # ignore_goal_validity, as planner-distillation's farm_chipmunk.py: the goal's pusher is a placeholder (its
    # epsilon is 1e9), and (0, 0) is outside the workspace.
    planner.search(start, goal, torch.zeros(1), int(problem["max_expansions"]), hysteresis, True)
    wall = time.perf_counter() - t0
    profile = planner.get_profiler_info()
    costs = np.array(profile[9], dtype=np.float64)
    costs[costs >= C_UNSOLVED] = UNSOLVED
    solved = np.nonzero(costs < UNSOLVED)[0]
    save({"cost_v_expansion_list": costs.tolist(),
          "path_cost_list": [float(c) for c in np.unique(costs[solved])[::-1]],
          "expansion_list": [int(e) for e in profile[8]], "expansion_counter": int(profile[7]),
          "first_solution_expansion": int(solved[0]) if len(solved) else None, "wall_time_s": wall,
          "planner": planner_name, "hysteresis": hysteresis}, out_dir, out_file)
    best = costs[solved].min() if len(solved) else None
    print(f"{out_file}: best cost {best}, first solution at {solved[0] if len(solved) else None}, "
          f"{int(profile[7])} expansions, {wall:.2f} s")


def save(result, out_dir, out_file):
    os.makedirs(out_dir, exist_ok=True)
    tmp = out_file + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(result, f)
    os.replace(tmp, out_file)  # a run killed mid-write leaves no result, so the farm reruns it


def run_sst(model, index, problem, world, out_dir, out_file):
    """The SST solve loop for baseline_SST, on sst.cpp (see sst_run.py). OMPL's RNG is seeded with INDEX + 1."""
    import sst_run

    run = sst_run.SSTRun(build.sst_module(model).SST(problem, world.contiguous().float(), index + 1))
    t0 = time.perf_counter()
    run.run(max_expansion=int(problem["max_expansions"]))
    wall = time.perf_counter() - t0
    costs = np.array(run.cost_v_expansion_list, dtype=np.float64)
    solved = np.nonzero(costs < UNSOLVED / 10)[0]
    save({"cost_v_expansion_list": run.cost_v_expansion_list, "path_cost_list": run.path_cost_list,
          "expansion_list": run.expansion_list, "expansion_counter": run.expansion_counter,
          "dynamics_calls": run.dynamics_call_count,
          "first_solution_expansion": int(solved[0]) if len(solved) else None, "wall_time_s": wall,
          "planner": "baseline_SST", "seed": index + 1}, out_dir, out_file)
    best = costs[solved].min() if len(solved) else None
    print(f"{out_file}: best cost {best}, first solution at {solved[0] if len(solved) else None}, "
          f"{run.expansion_counter} expansions, {wall:.2f} s")


if __name__ == "__main__":
    main()
