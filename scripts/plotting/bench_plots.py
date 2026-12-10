"""Shared plotting: result folders, the statistics and the success / cost figure pair.

The statistics are stats.variant_statistics: 95% confidence intervals, and the cost shown once the success rate is
above 50%. The figures are 4 x 3 in, Times New Roman, log expansions, with shaded intervals (rasterized, so PDFs stay
small).
"""
import contextlib
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the repo: problems/, results/, plots/
# The cost multiplier and the first expansion of the cost plot, per model (the kinematic cost is a length; 0.2 turns it into seconds)
COST_ARGS = {"kinematic": {"cost_multiplier": 0.2, "cost_exp_min": 100},
             "kinodynamic": {"cost_multiplier": 1.0, "cost_exp_min": 1000},
             "hovercraft": {"cost_multiplier": 1.0, "cost_exp_min": 1000}}
EXPANSION_LIMIT = 50000  # the car problems' max_expansions


def folders(model, results=os.path.join(ROOT, "results")):
    """The result folders of a car model, one per problem configuration, in order."""
    problems = json.load(open(os.path.join(ROOT, "problems", f"{model}.json")))
    configs = dict.fromkeys(os.path.splitext(os.path.basename(p["config"]))[0] for p in problems)
    return [os.path.join(results, model, c) for c in configs]


def variant_statistics(result_folders, variants, limit):
    with contextlib.redirect_stdout(io.StringIO()):  # the copied code prints progress
        return stats.variant_statistics(result_folders, variants, limit)


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "pdf.fonttype": 42,
                         "ps.fonttype": 42, "font.size": 12})


def panel(st, runs, limit, out_success, out_cost, cost_multiplier=1.0, cost_min=1000, success_min=100,
          legend_loc=None):
    """Success rate and cost vs expansions. st: variant_statistics' dict. runs: (variant, label, colour, line style),
    drawn in order. out_success, out_cost: paths without extension (.pdf and .png are written). legend_loc: the
    success figure's legend place (the cost figure's is "best"); None draws no legends."""
    style()
    x = np.arange(limit)
    for kind, out in (("success", out_success), ("cost", out_cost)):
        fig, ax = plt.subplots(figsize=(4, 3))
        for v, label, c, ls in runs:
            s = st[v]
            if kind == "success":
                y, lo, hi, ok = s["success_rate"] * 100, s["success_ci_low"] * 100, s["success_ci_high"] * 100, x >= 0
            else:
                ok = np.isfinite(s["cost_mean"]) & np.isfinite(s["cost_ci"])
                y = s["cost_mean"] * cost_multiplier
                lo, hi = y - s["cost_ci"] * cost_multiplier, y + s["cost_ci"] * cost_multiplier
            if ok.any():
                ax.plot(x[ok], y[ok], color=c, linestyle=ls, linewidth=2, label=label)
                ax.fill_between(x[ok], lo[ok], hi[ok], color=c, alpha=0.2, rasterized=True)
        ax.set_xlabel("Expansions", fontsize=16)
        ax.set_xscale("log")
        if kind == "success":
            ax.axhline(y=50, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="50% threshold")
            ax.set_ylabel("Success (%)", fontsize=16)
            ax.set_xlim(success_min, limit)
            ax.set_ylim(0, 100)
        else:
            ax.set_ylabel("Cost (seconds)", fontsize=16)
            ax.set_xlim(cost_min, limit)
        if legend_loc is not None:
            ax.legend(fontsize=9, loc=legend_loc if kind == "success" else "best")
        fig.tight_layout()
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)


SWAP_LIMIT = 100000  # the T-swap problems' max_expansions
P500 = "denseSparseHysteresisStatic.500_rank"


def swap_statistics(results, sets):
    """Statistics of T-swap result sets. sets: {variant name: results set under results/}, each 300 runs of P500.
    The copied code reads <name>_<n>_<n>_<variant>.pkl, so the results are linked under such names."""
    import glob
    import tempfile
    links = tempfile.mkdtemp(prefix="swap_links_")
    for variant, d in sets.items():
        files = glob.glob(os.path.join(results, d, "*", f"*_{P500}.pkl"))
        assert len(files) == 300, (d, len(files))
        for f in files:
            os.symlink(f, os.path.join(links, os.path.basename(f).split("_dense")[0] + f"_0_{variant}.pkl"))
    return variant_statistics([links], list(sets), SWAP_LIMIT)


def report(st, runs, limit, cost_multiplier=1.0):
    """The numbers the write-up quotes: final success, the expansion where the success rate reaches 50%, and the
    mean cost at 5k (cars) or 10k and at the limit."""
    for v, label, _, _ in runs:
        s = st[v]
        sr, ok = s["success_rate"], np.isfinite(s["cost_mean"])
        half = int(np.argmax(sr >= 0.5)) if (sr >= 0.5).any() else None
        at = lambda e: f"{s['cost_mean'][e] * cost_multiplier:.3f}" if ok[e] else "nan"
        print(f"{label}: success {100 * sr[-1]:.1f}% at {limit}, 50% at {half}, mean cost at {limit // 10} "
              f"{at(limit // 10 - 1)}, at {limit} {at(limit - 1)}")
