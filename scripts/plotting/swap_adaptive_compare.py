# IGHA* (legacy h) vs Adaptive IGHA* runs on the 300 T-swap candidates.
#   python scripts/plotting/swap_adaptive_compare.py [RESULT_SET ...]   (default: pusht_swap_adaptive pusht_swap_adaptive_first_inf)
import glob, os, pickle, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo
P = "denseSparseHysteresisStatic.500_rank"
def load(d):
    return {os.path.basename(f).split("_dense")[0]: pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(ROOT, "results", d, "*", f"*_{P}.pkl"))}
sets = ["pusht_swap_candidates"] + (sys.argv[1:] or ["pusht_swap_adaptive", "pusht_swap_adaptive_first_inf"])
runs = {d: load(d) for d in sets}
for d, r in runs.items():
    first = [x["first_solution_expansion"] for x in r.values() if x["first_solution_expansion"] is not None]
    best = [min(x["path_cost_list"]) for x in r.values() if x["path_cost_list"]]
    fc = [x["path_cost_list"][0] for x in r.values() if x["path_cost_list"]]
    wall = [x["wall_time_s"] for x in r.values()]
    if not r:
        continue
    print(f"{d}: {len(r)} run, {len(first)} solved", end="")
    if first:
        print(f"; first solution at median {np.median(first):.0f} expansions (p90 {np.percentile(first, 90):.0f}); "
              f"first cost median {np.median(fc):.2f} s, best at 100k median {np.median(best):.2f} s", end="")
    print(f"; wall median {np.median(wall):.0f} s")
a, b = runs.get("pusht_swap_adaptive_first_inf", {}), runs["pusht_swap_candidates"]
both = [k for k in a if a[k]["path_cost_list"] and k in b and b[k]["path_cost_list"]]
for k in sorted(both, key=lambda k: int(k.split("_")[1])):
    print(f"  {k}: IGHA* first {b[k]['first_solution_expansion']} best {min(b[k]['path_cost_list']):.2f} | "
          f"rho inf->2 first {a[k]['first_solution_expansion']} best {min(a[k]['path_cost_list']):.2f}")
