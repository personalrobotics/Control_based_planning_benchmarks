"""IGHA*, Bi-IGHA* and SST per car model: success rate and cost vs expansions.

    python scripts/plotting/plot_overlay.py [--models kinematic kinodynamic hovercraft] [--results results] [--out plots/overlay]
Writes OUT/<model>/{success_rate,cost}_vs_expansions.{pdf,png}.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_plots as plotting  # noqa: E402

P = "denseSparseHysteresisStatic.250_rank"
RUNS = [  # (variant, label, colour, line style): the Bi-IGHA* paper's colours
    (P, "IGHA*", (0.761, 0.647, 0.812), "-"),
    (f"bidirectional_{P}", "Bi-IGHA*", (0.651, 0.859, 0.627), "-"),
    ("baseline_SST", "SST", (0.5, 0.5, 0.5), "-"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["kinematic", "kinodynamic", "hovercraft"])
    ap.add_argument("--results", default=os.path.join(plotting.ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(plotting.ROOT, "plots", "overlay"))
    args = ap.parse_args()
    for model in args.models:
        st = plotting.variant_statistics(plotting.folders(model, os.path.abspath(args.results)),
                                         [v for v, _, _, _ in RUNS], plotting.EXPANSION_LIMIT)
        runs = [r for r in RUNS if r[0] in st]
        missing = [r[1] for r in RUNS if r[0] not in st]
        if missing:
            print(f"{model}: no results for {', '.join(missing)}")
        a = plotting.COST_ARGS[model]
        out = os.path.join(args.out, model)
        plotting.panel(st, runs, plotting.EXPANSION_LIMIT, os.path.join(out, "success_rate_vs_expansions"),
                       os.path.join(out, "cost_vs_expansions"), a["cost_multiplier"], a["cost_exp_min"],
                       success_min=10, legend_loc="lower right")
        print(model)
        plotting.report(st, runs, plotting.EXPANSION_LIMIT, a["cost_multiplier"])


if __name__ == "__main__":
    main()
