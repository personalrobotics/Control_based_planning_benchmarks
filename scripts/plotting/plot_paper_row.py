"""The panels for the Adaptive IGHA* write-up, in the style of the Bi-IGHA* paper's success/cost row: success rate and
cost vs expansions for R^3 (kinematic), R^4 (kinodynamic), R^6 (hovercraft) and the T swap, without legends (the tex
draws the legend, so the method's name stays a macro there).

    python plot_paper_row.py SWAP_RESULTS [OUT=plots/paper_row]
Cars: IGHA*, Bi-IGHA* and SST (the Bi-IGHA* paper's colours) and Adaptive IGHA* C1/C3 with the fastest h_ada of the
sweep per model (results/<model>/). Swap: SWAP_RESULTS holds pusht_swap_candidates (IGHA*), pusht_swap_adaptive_inf
(C1) and pusht_swap_adaptive_first_inf (C3). A baseline is drawn only when its results exist and it solves at least
MIN_SUCCESS of the problems within the budget; OUT/absent.txt says which are not drawn and why, for the caption.
Writes OUT/<panel>_{success,cost}.{pdf,png}.
"""
import glob
import os
import sys

import bench_plots as plotting

MIN_SUCCESS = 0.10
P250 = "denseSparseHysteresisStatic.250_rank"
FASTEST = {"kinematic": "grid4", "kinodynamic": "w4", "hovercraft": "grid4"}  # cars_adaptive_compare.py's sweep
COLOURS = {  # the Bi-IGHA* paper's IGHA* / Bi-IGHA* / SST colours; the tex legend matches
    "IGHA*": ((0.761, 0.647, 0.812), "-"),
    "Bi-IGHA*": ((0.651, 0.859, 0.627), "-"),
    "SST": ((0.5, 0.5, 0.5), "-"),
    "C1": ((0.839, 0.153, 0.157), "-"),
    "C3": ((0.122, 0.467, 0.706), "--"),  # dashed and drawn last: it lies on C1 until the first solution
}
PANEL_NAME = {"kinematic": "R^3", "kinodynamic": "R^4", "hovercraft": "R^6", "swap": "Swap-T"}


def shown(name, st, variants, limit, absent):
    """The (variant, label, colour, style) runs to draw: Adaptive IGHA* always, a baseline when it solves enough."""
    runs = []
    for label in ("IGHA*", "Bi-IGHA*", "SST", "C1", "C3"):
        v = variants.get(label)
        if v is None or v not in st:
            absent.append(f"{PANEL_NAME[name]} {label}: no results")
            continue
        rate = st[v]["success_rate"][-1]
        if label in ("IGHA*", "Bi-IGHA*", "SST") and rate < MIN_SUCCESS:
            absent.append(f"{PANEL_NAME[name]} {label}: solves {100 * rate:.1f}% within {limit} expansions")
            continue
        runs.append((v, None, *COLOURS[label]))
    return runs


def main(swap_results, out):
    absent = []
    for model, h in FASTEST.items():
        variants = {"IGHA*": P250, "Bi-IGHA*": f"bidirectional_{P250}", "SST": "baseline_SST",
                    "C1": f"adaptiveC1.{h}_{P250}", "C3": f"adaptiveC3.{h}_{P250}"}
        folders = plotting.folders(model)
        present = {k: v for k, v in variants.items()
                   if any(glob.glob(os.path.join(d, f"*_{v}.pkl")) for d in folders)}
        st = plotting.variant_statistics(folders, list(present.values()), plotting.EXPANSION_LIMIT)
        a = plotting.COST_ARGS[model]
        plotting.panel(st, shown(model, st, present, plotting.EXPANSION_LIMIT, absent), plotting.EXPANSION_LIMIT,
                       os.path.join(out, f"{model}_success"), os.path.join(out, f"{model}_cost"),
                       a["cost_multiplier"], a["cost_exp_min"], success_min=10)
    sets = {"IGHA*": "pusht_swap_candidates", "C1": "pusht_swap_adaptive_inf", "C3": "pusht_swap_adaptive_first_inf"}
    st = plotting.swap_statistics(swap_results, sets)
    plotting.panel(st, shown("swap", st, {k: k for k in sets}, plotting.SWAP_LIMIT, absent), plotting.SWAP_LIMIT,
                   os.path.join(out, "swap_success"), os.path.join(out, "swap_cost"), success_min=100)
    open(os.path.join(out, "absent.txt"), "w").write("\n".join(absent) + "\n")
    print("\n".join(absent))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(plotting.ROOT, "plots", "paper_row"))
