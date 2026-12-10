"""Build ighastar's search against envs/paper_env.h, and turn an exported problem into a planner config.

ighastar is a dependency: its search (ighastar.cpp) is compiled with this repo's
environment, as Navigation_dynamics_models_cuda does.
"""
import functools
import os

from ighastar.scripts.common_utils import BASE_DIR, CXX_STD_FLAG, env_header_flag
from ighastar.scripts.fetch_robin_hood import ensure_robin_hood
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # the repo
ENV_DIR = os.path.join(ROOT, "envs")
SRC_DIR = os.path.join(ROOT, "src")  # sst.cpp, sst_pusht.cpp
MODELS = {"kinematic": 0, "kinodynamic": 1, "hovercraft": 2}


def extension(model, sources, name, extra_includes=(), extra_ldflags=()):
    """Compile sources (ighastar's search, the self-test probe, or SST) against paper_env.h for one model."""
    src = os.path.join(str(BASE_DIR), "src")
    includes = [ENV_DIR, os.path.join(ENV_DIR, "reeds_shepp"),
                os.path.join(src, "Environments", "include"), os.path.join(src, "utils"), src, *extra_includes]
    flags = [CXX_STD_FLAG, "-O3", "-fopenmp", env_header_flag("paper_env.h"), f"-DPAPER_MODEL={MODELS[model]}"]
    robin = ensure_robin_hood(quiet=True)  # same hash-map backend as create_planner
    if robin is not None:
        includes.append(str(robin))
        flags.append("-DIGHA_USE_ROBIN_HOOD")
    return load(name=f"{name}_{model}", sources=[*sources, os.path.join(ENV_DIR, "reeds_shepp", "reeds_shepp.cpp")],
                extra_include_paths=includes, extra_cflags=flags, extra_ldflags=["-fopenmp", *extra_ldflags],
                verbose=False)


@functools.lru_cache(maxsize=None)
def planner_module(model):
    return extension(model, [os.path.join(str(BASE_DIR), "src", "ighastar.cpp")], "ighastar_paper")


@functools.lru_cache(maxsize=None)
def sst_module(model):
    """sst.cpp (OMPL's SST on paper_env.h's dynamics). OMPL_ROOT: an OMPL install (include/ompl-*, lib)."""
    root = os.environ.get("OMPL_ROOT")
    if not root:
        raise SystemExit("set OMPL_ROOT to an OMPL install (see the README)")
    include = next(os.path.join(root, "include", d) for d in sorted(os.listdir(os.path.join(root, "include")))
                   if d.startswith("ompl"))
    lib = os.path.join(root, "lib")
    return extension(model, [os.path.join(SRC_DIR, "sst.cpp")], "sst",
                     extra_includes=[include, os.environ.get("EIGEN_INCLUDE", "/usr/include/eigen3")],
                     extra_ldflags=[f"-L{lib}", "-lompl", f"-Wl,-rpath,{lib}"])


def _ompl():
    root = os.environ.get("OMPL_ROOT")
    if not root:
        raise SystemExit("set OMPL_ROOT to an OMPL install (see the README)")
    include = next(os.path.join(root, "include", d) for d in sorted(os.listdir(os.path.join(root, "include")))
                   if d.startswith("ompl"))
    return include, os.path.join(root, "lib")


@functools.lru_cache(maxsize=None)
def pusht_sst_module(agents, tees):
    """sst_pusht.cpp against IGHAStar's pusht_multi.h, with create_planner's pusht_multi flags, plus OMPL."""
    import pathlib

    from ighastar.scripts.common_utils import _cxx_std_flag

    src = os.path.join(str(BASE_DIR), "src")
    chip = pathlib.Path(os.environ.get("PUSHT_CHIPMUNK_DIR") or pathlib.Path(BASE_DIR).parent.parent / "pusht_ext" / "Chipmunk2D")
    chip_c = sorted(str(p) for p in (chip / "src").glob("*.c") if p.name != "cpHastySpace.c")
    include, lib = _ompl()
    includes = [os.path.join(src, "Environments", "include"), os.path.join(src, "utils"), src, str(chip / "include"),
                include, os.environ.get("EIGEN_INCLUDE", "/usr/include/eigen3")]
    flags = [_cxx_std_flag(), "-O3", "-fopenmp", "-DNDEBUG", "-DCP_USE_DOUBLES=1",
             f"-DPUSHT_MULTI_AGENTS={agents}", f"-DPUSHT_MULTI_TEES={tees}"]
    robin = ensure_robin_hood(quiet=True)
    if robin is not None:
        includes.append(str(robin))
        flags.append("-DIGHA_USE_ROBIN_HOOD")
    return load(name=f"sst_pusht_a{agents}_t{tees}", sources=[os.path.join(SRC_DIR, "sst_pusht.cpp"), *chip_c],
                extra_include_paths=includes, extra_cflags=flags,
                extra_ldflags=["-fopenmp", "-lm", f"-L{lib}", "-lompl", f"-Wl,-rpath,{lib}"], verbose=False)


def plain(value):
    """Tensors and numpy scalars to Python values, for the pybind config dict."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    return value.tolist() if hasattr(value, "tolist") else value


def planner_config(info, search_res, anchor_res, omp_threads=1):
    return {"experiment_info_default": {
        "omp_threads": omp_threads,  # per search direction
        "resolution": search_res,
        "division_factor": info["division_factor"],
        "epsilon": info["epsilon"],
        "LCR": anchor_res,
        # Python joins any two vertices that share an anchor cell; it checks no segment.
        "near_meet_config": {"solver": "geometric", "num_interpolation_points": 0, "num_perturbations": 0},
        # Python's backward search starts only at the goal.
        "goal_sampling_config": {"enabled": False},
        "node_info": plain(info["node_info"]),
    }}
