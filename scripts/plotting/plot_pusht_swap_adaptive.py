"""Success rate and cost vs expansions on the 300 T-swap candidates: IGHA* (legacy h) and Adaptive IGHA*, cases C1
(rho inf) and C3 (rho inf until the first solution, then rho 2), both with h_admissible and h_ada = mj_pusht #26.

    python plot_pusht_swap_adaptive.py RESULTS [OUT=plots/pusht_swap_adaptive]
RESULTS holds pusht_swap_candidates, pusht_swap_adaptive_first_inf and pusht_swap_adaptive_inf (a copy from
solaris). Writes OUT/{success_rate,cost}_vs_expansions.{png,pdf}.
"""
import os
import sys

import bench_plots as plotting

RUNS = [  # (variant, label, colour, line style); C3 dashed and drawn last: it lies on C1 until the first solution
    ("IGHA", "IGHA* (h legacy)", "#7f7f7f", "-"),
    ("C1", r"A-IGHA* C1 ($\rho$ = $\infty$)", "#d62728", "-"),
    ("C3", r"A-IGHA* C3 ($\rho$ = $\infty$ $\to$ 2)", "#1f77b4", "--"),
]
SETS = {"IGHA": "pusht_swap_candidates", "C1": "pusht_swap_adaptive_inf", "C3": "pusht_swap_adaptive_first_inf"}

out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(plotting.ROOT, "plots", "pusht_swap_adaptive")
st = plotting.swap_statistics(sys.argv[1], SETS)
plotting.panel(st, RUNS, plotting.SWAP_LIMIT, os.path.join(out, "success_rate_vs_expansions"),
               os.path.join(out, "cost_vs_expansions"), legend_loc="upper left")
plotting.report(st, RUNS, plotting.SWAP_LIMIT)
