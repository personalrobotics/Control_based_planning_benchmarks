"""IGHA* vs Adaptive IGHA* (each case and h_ada of cars_adaptive.sh) on the car models: per variant, success at the
budget, expansions to the first solution, termination, and best cost against IGHA*'s on the same problem. As in the
plots, only solutions found within the budget count (not the post-search goal check's).

    python cars_adaptive_compare.py [RESULTS=results]
"""
import glob
import os
import pickle
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the repo
RESULTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
BASE = "denseSparseHysteresisStatic.250_rank"
NAME = re.compile(r"^(.*_\d+_\d+)_((?:adaptiveC\d\.[a-z0-9]+_)?denseSparseHysteresisStatic\.250_rank)\.pkl$")


def load(model):
    runs = {}
    for f in glob.glob(os.path.join(RESULTS, model, "*", "*.pkl")):
        m = NAME.match(os.path.basename(f))
        if m:
            runs.setdefault(m.group(2), {})[os.path.basename(os.path.dirname(f)) + "/" + m.group(1)] = f
    return runs


LIMIT = 50000


def within(d):
    """(first solution expansion or inf, best cost or None), within the budget."""
    c = np.array(d["cost_v_expansion_list"][:LIMIT])
    ok = np.nonzero(c < 1e8)[0]
    return (ok[0] if len(ok) else np.inf), (c[ok].min() if len(ok) else None)


def summary(files, base):
    first, term, rel, n = [], 0, [], 0
    for key, f in files.items():
        d = pickle.load(open(f, "rb"))
        n += 1
        fs, best = within(d)
        first.append(fs)
        term += d["expansion_counter"] < LIMIT
        b = base.get(key)
        if best is not None and b is not None and within(b)[1] is not None:
            rel.append(best / within(b)[1])
    first = np.array(first)
    solved = np.isfinite(first)
    return (f"{n:4d} run, {100 * solved.mean():5.1f}% solved, first solution median "
            f"{np.median(first):7.0f} (solved: mean {first[solved].mean():7.0f}), terminated {term:3d}, "
            f"best cost / IGHA*'s: median {np.median(rel):.4f}, mean {np.mean(rel):.4f}, worse on {np.sum(np.array(rel) > 1 + 1e-4)}")


for model in ("kinematic", "kinodynamic", "hovercraft"):
    runs = load(model)
    if BASE not in runs:
        continue
    base = {k: pickle.load(open(f, "rb")) for k, f in runs[BASE].items()}
    print(model)
    for v in sorted(runs, key=lambda v: (v != BASE, v)):
        print(f"  {v.replace('_' + BASE, '') if v != BASE else 'IGHA*':22s} {summary(runs[v], base)}")
