"""T-swap candidates (2 Ts, 1 pusher, open board): each T's goal is the other T's start pose.

    python gen_pusht_swap.py N            -> problems/pusht_swap_candidates.json (the first N valid draws)
    python gen_pusht_swap.py --select K   -> problems/pusht_swap.json: the K lowest-index candidates that IGHA*
                                             solved (results/pusht_swap_candidates), and their results copied to
                                             results/pusht_swap

Candidate i is drawn with numpy's default_rng(i): the pusher anywhere on the 512 px board, each T's centre in
[80, 432] px with any yaw, the two Ts at least 100 px apart (so each T is at least 100 px from its goal, the
2T1O generator's filter). A draw is kept if pusht_multi's own validity check accepts its start (with the same
shapes, its swapped goal is then valid too). State: pusher xy, T1 x y yaw, T2 x y yaw, then 8 velocities (0).
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo
CONFIG = "configs/pusht_swap.yml"
PLANNER = "denseSparseHysteresisStatic.500_rank"


def draw(i):
    rng = np.random.default_rng(i)
    while True:
        pusher = rng.uniform(20, 492, 2)
        t1, t2 = rng.uniform(80, 432, 2), rng.uniform(80, 432, 2)
        if np.linalg.norm(t1 - t2) >= 100:
            break
    y1, y2 = rng.uniform(-np.pi, np.pi, 2)
    start = np.zeros(16)
    start[0:2], start[2:5], start[5:8] = pusher, [*t1, y1], [*t2, y2]
    goal = start.copy()
    goal[2:5], goal[5:8] = start[5:8], start[2:5]
    return start, goal


def generate(n):
    from ighastar.scripts.common_utils import create_planner

    planner = create_planner(yaml.safe_load(open(os.path.join(HERE, CONFIG))), bidirectional=False)
    out, i = [], 0
    while len(out) < n:
        start, goal = draw(i)
        if bool(planner.check_validity_batched(torch.tensor(start[None], dtype=torch.float32), torch.zeros(1))[0]):
            out.append({"key": f"swap_{i}", "draw": i, "start": start.tolist(), "goal": goal.tolist(),
                        "config": CONFIG, "max_expansions": 100000})
        i += 1
    json.dump(out, open(os.path.join(HERE, "problems", "pusht_swap_candidates.json"), "w"), indent=1)
    print(f"{n} valid candidates from {i} draws")


def select(k):
    import pickle

    cands = json.load(open(os.path.join(HERE, "problems", "pusht_swap_candidates.json")))
    src = os.path.join(HERE, "results", "pusht_swap_candidates", "pusht_swap")
    dst = os.path.join(HERE, "results", "pusht_swap", "pusht_swap")
    os.makedirs(dst, exist_ok=True)
    chosen, done = [], 0
    for c in cands:  # in draw order
        f = os.path.join(src, f"{c['key']}_{PLANNER}.pkl")
        if not os.path.exists(f):
            raise SystemExit(f"{c['key']} not farmed yet: farm every candidate before selecting")
        done += 1
        if pickle.load(open(f, "rb"))["first_solution_expansion"] is not None:
            chosen.append(c)
            shutil.copy2(f, dst)
        if len(chosen) == k:
            break
    json.dump(chosen, open(os.path.join(HERE, "problems", "pusht_swap.json"), "w"), indent=1)
    print(f"{len(chosen)} solved among the first {done} candidates -> problems/pusht_swap.json")


if __name__ == "__main__":
    select(int(sys.argv[2])) if sys.argv[1] == "--select" else generate(int(sys.argv[1]))
