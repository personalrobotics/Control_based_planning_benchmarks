"""Is pusht_multi's one-T heuristic (pusht_goal::rearrange_bound) admissible and consistent on farmed trees?

    python admissibility_check.py TREES_DIR [EVERY=10] [PROCS=32]
TREES_DIR is planner-distillation's artifacts/pusht_phys10k/trees (on solaris): IGHA* trees farmed with the
ighastar-pin-rest-phys pin, whose one-T heuristic is rearrange_bound(to_box=False). Every EVERY-th tree is read.

- path: on each tree's best path, h(v) <= best_cost - g(v). The path's own remaining cost is achievable, so h above it
  is a proven overestimate (no violation does not prove admissibility).
- edge (consistency): h(u) <= w(u, v) + h(v) on every tree edge.
- speed: the bound assumes the pusher and the T move at most max_agent_vel px/s, and the T rotates at most
  max_agent_vel / 40 rad/s. Per edge: the largest pusher and T displacement and T rotation, against one edge's worth.
Both heuristics are checked: to_box=False (the planner's, to the goal centre) and to_box=True (the labeler's).
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

EPS = np.array([1e9, 1e9, 20.0, 20.0, 0.349, 1e9, 1e9, 5.0, 5.0, 0.05], np.float32)  # mj_params_chipmunk_phys.yml
V = 150.0                                     # max_agent_vel
TEE_V = float(os.environ.get("TEE_V", V))     # the T's speed the move term assumes (rearrange_bound: max_agent_vel)
YAW_PX, AGENT_R, DISK_Y, DISK_R = 40.0, 15.0, 45.94, 76.6  # pusht_goal.h
MOVING_V, MOVING_W = 1.0, 0.01


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def bound(p, goal, to_box):
    """pusht_goal::rearrange_bound for rows of p, in float64."""
    p, goal = p.astype(np.float64), goal.astype(np.float64)
    e = EPS if to_box else np.zeros_like(EPS)
    dx = np.maximum(0, np.abs(p[:, 2] - goal[2]) - e[2])
    dy = np.maximum(0, np.abs(p[:, 3] - goal[3]) - e[3])
    dth = np.maximum(0, np.abs(wrap(p[:, 4] - goal[4])) - e[4])
    move = np.maximum(np.hypot(dx, dy) / TEE_V, YAW_PX * dth / V)
    at_goal = ((np.abs(p[:, 2] - goal[2]) < EPS[2]) & (np.abs(p[:, 3] - goal[3]) < EPS[3])
               & (np.abs(wrap(p[:, 4] - goal[4])) < EPS[4]) & (np.abs(p[:, 7]) < EPS[7])
               & (np.abs(p[:, 8]) < EPS[8]) & (np.abs(p[:, 9]) < EPS[9]))
    moving = (np.abs(p[:, 7]) > MOVING_V) | (np.abs(p[:, 8]) > MOVING_V) | (np.abs(p[:, 9]) > MOVING_W)
    cx, cy = p[:, 2] - np.sin(p[:, 4]) * DISK_Y, p[:, 3] + np.cos(p[:, 4]) * DISK_Y
    gap = np.hypot(p[:, 0] - cx, p[:, 1] - cy) - AGENT_R - DISK_R
    approach = np.where(at_goal | moving, 0.0, np.maximum(gap, 0) / V)
    return approach + move


def check(path):
    t = np.load(path)
    poses, parents, g, f = t["poses"], t["parents"], t["g"].astype(np.float64), t["f"].astype(np.float64)
    goal, best, bi = t["goal"], float(t["best_cost"]), int(t["best_index"])
    out = {"stored_h_err": float(np.abs((f - g) - bound(poses, goal, False)).max())}
    e = np.nonzero(parents >= 0)[0]
    u = parents[e]
    w = g[e] - g[u]
    disp = lambda a, b: np.hypot(poses[e, a] - poses[u, a], poses[e, b] - poses[u, b])
    out["w_max"] = float(w.max())
    out["pusher_px"] = float(disp(0, 1).max())
    out["tee_px"] = float(disp(2, 3).max())
    out["tee_rad"] = float(np.abs(wrap(poses[e, 4] - poses[u, 4])).max())
    out["tee_px_ge_edge"] = int((disp(2, 3) > V * w + 1e-3).sum())
    out["tee_rad_ge_edge"] = int((np.abs(wrap(poses[e, 4] - poses[u, 4])) > V * w / YAW_PX + 1e-6).sum())
    out["edges"] = int(len(e))
    path_idx = [bi]
    while parents[path_idx[-1]] >= 0:
        path_idx.append(int(parents[path_idx[-1]]))
    path_idx = np.array(path_idx)
    for to_box in (False, True):
        h = bound(poses, goal, to_box)
        k = "box" if to_box else "centre"
        over = h[path_idx] - (best - g[path_idx])
        out[f"path_{k}_viol"] = int((over > 1e-4).sum())
        out[f"path_{k}_max"] = float(over.max())
        inc = h[u] - (w + h[e])
        out[f"edge_{k}_viol"] = int((inc > 1e-4).sum())
        out[f"edge_{k}_max"] = float(inc.max())
    out["path_len"] = int(len(path_idx))
    return out


if __name__ == "__main__":
    trees = sorted(glob.glob(os.path.join(sys.argv[1], "problem_*.npz")))
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    procs = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    with Pool(procs) as pool:
        rs = pool.map(check, trees[::every])
    n = len(rs)
    s = lambda k: sum(r[k] for r in rs)
    m = lambda k: max(r[k] for r in rs)
    q = lambda k: np.percentile([r[k] for r in rs], [50, 99])
    print(f"TEE_V {TEE_V} px/s")
    print(f"{n} trees, {s('edges')} edges, {s('path_len')} best-path vertices")
    print(f"stored h vs to_box=False recomputed: max |diff| {m('stored_h_err'):.2e} s; edge cost max {m('w_max'):.3f} s")
    print(f"per edge (one edge of {V} px/s = {V * 0.33:.1f} px, {V * 0.33 / YAW_PX:.2f} rad): pusher max {m('pusher_px'):.1f} px, "
          f"T max {m('tee_px'):.1f} px (p50/p99 of tree maxima {q('tee_px').round(1)}), T max {m('tee_rad'):.2f} rad")
    print(f"edges where the T outruns the bound: translation {s('tee_px_ge_edge')}, rotation {s('tee_rad_ge_edge')}")
    for k in ("centre", "box"):
        print(f"to_box={k == 'box'}: best-path overestimates {s(f'path_{k}_viol')} vertices in "
              f"{sum(r[f'path_{k}_viol'] > 0 for r in rs)} trees (max {m(f'path_{k}_max'):.3f} s); "
              f"inconsistent edges {s(f'edge_{k}_viol')} in {sum(r[f'edge_{k}_viol'] > 0 for r in rs)} trees "
              f"(max {m(f'edge_{k}_max'):.3f} s)")
