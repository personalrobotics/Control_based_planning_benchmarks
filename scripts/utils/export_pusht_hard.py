"""The 100 hardest single-T Push-T problems of the planner-distillation pool, ranked by the expansions IGHA* needed
for its first solution.

    python export_pusht_hard.py TREES_DIR [N=100]
TREES_DIR is planner-distillation's artifacts/pusht_phys10k/trees (on solaris): one tree per problem, farmed with the
ighastar-pin-rest-phys pin and configs/pusht/mj_params_chipmunk_phys.yml at a 40k cap (all 10,000 solved). Writes
problems/pusht_single.json: start, goal (pusht_multi with one T: pusher xy, T x y yaw, then velocities), the
problem's seed and index, and the pin's first-solution expansion and best cost. The benchmark runs them with
IGHAStar main's pusht_multi (configs/pusht_single.yml).
"""
import glob
import json
import os
import sys

import numpy as np

trees, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100
rows = []
for f in sorted(glob.glob(os.path.join(trees, "problem_*.npz"))):
    t = np.load(f)  # npz arrays load lazily: only these scalars are read
    rows.append({"key": f"pusht_{int(t['problem_idx'])}", "problem_idx": int(t["problem_idx"]), "seed": int(t["seed"]),
                 "start": t["start"].tolist(), "goal": t["goal"].tolist(),
                 "pin_first_solution": int(t["first_solution"]), "pin_best_cost": float(t["best_cost"]),
                 "pin_expansions": int(t["expansions"])})
solved = [r for r in rows if r["pin_first_solution"] >= 0]
hard = sorted(solved, key=lambda r: (-r["pin_first_solution"], r["problem_idx"]))[:n]
for r in hard:
    r.update({"config": "configs/pusht_single.yml", "max_expansions": 100000})
out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "problems", "pusht_single.json")
json.dump(hard, open(out, "w"), indent=1)
print(f"{len(rows)} problems, {len(solved)} solved; the {len(hard)} hardest need "
      f"{hard[-1]['pin_first_solution']}-{hard[0]['pin_first_solution']} expansions -> {out}")
