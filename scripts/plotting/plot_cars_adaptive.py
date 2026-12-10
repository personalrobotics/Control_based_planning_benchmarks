"""Success rate and cost vs expansions per car model: IGHA* and Adaptive IGHA* C1 and C3 with one h_ada.

    python plot_cars_adaptive.py [H_ADA=grid2] [OUT=plots/cars_adaptive]
H_ADA is one h_ada for every model, or one per model: kinematic=grid4,kinodynamic=w4,hovercraft=grid4 (the legend
then names it). Reads results/<model>/<config>/ (IGHA*'s and cars_adaptive.sh's results). Writes
OUT/<model>/{success_rate,cost}_vs_expansions.{png,pdf}.
"""
import os
import sys

import bench_plots as plotting

H = sys.argv[1] if len(sys.argv) > 1 else "grid2"
H_OF = dict(kv.split("=") for kv in H.split(",")) if "=" in H else {}
LEGEND_H = {"w2": "2h", "w4": "4h", "grid": "grid", "grid2": "2 grid", "grid3": "3 grid", "grid4": "4 grid"}
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(plotting.ROOT, "plots", "cars_adaptive")
P = "denseSparseHysteresisStatic.250_rank"


def runs(model):
    """(variant, label, colour, line style); C3 dashed, drawn last, as it can lie on C1."""
    h = H_OF.get(model, H)
    tag = f", $h_{{ada}}$ = {LEGEND_H.get(h, h)}" if H_OF else ""
    return [(P, "IGHA*", "#7f7f7f", "-"),
            (f"adaptiveC1.{h}_{P}", rf"A-IGHA* C1 ($\rho$ = $\infty${tag})", "#d62728", "-"),
            (f"adaptiveC3.{h}_{P}", rf"A-IGHA* C3 ($\rho$ = $\infty$ $\to$ 2{tag})", "#1f77b4", "--")]


for model in ("kinematic", "kinodynamic", "hovercraft"):
    r, a, limit = runs(model), plotting.COST_ARGS[model], plotting.EXPANSION_LIMIT
    st = plotting.variant_statistics(plotting.folders(model), [v for v, _, _, _ in r], limit)
    out = os.path.join(OUT, model)
    plotting.panel(st, r, limit, os.path.join(out, "success_rate_vs_expansions"), os.path.join(out, "cost_vs_expansions"),
                   a["cost_multiplier"], a["cost_exp_min"], success_min=10, legend_loc="lower right")
    print(model)
    plotting.report(st, r, limit, a["cost_multiplier"])
