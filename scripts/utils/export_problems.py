"""How problems/ and maps/ were made: the bidirectional-benchmark problems and the maps they use, exported from the
original benchmark sources (read only).

The problems are selected with the original benchmark loop, and each map is loaded with its own get_map, so the
arrays saved here are the ones the original searches received.

    python export_problems.py SOURCE_DIR
writes problems/<model>.json (one entry per problem, in the benchmark's order) and maps/<model>/<map>.npz.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

SRC = Path(sys.argv[1]).resolve()  # the original benchmark sources
OUT = Path(__file__).resolve().parents[2]  # the repo
CONFIGS = {  # the original benchmark's config lists
    "kinematic": ["Configs/kinematic_bidirectional_benchmark_new_node_1.yaml",
                  "Configs/kinematic_bidirectional_benchmark_new_node_2.yaml"],
    "kinodynamic": ["Configs/kinodynamic_bidirectional_benchmark_new.yaml",
                    "Configs/kinodynamic_bidirectional_benchmark.yaml"],
    "hovercraft": ["Configs/hovercraft_bidirectional_benchmark.yaml",  # the original benchmark's config list
                   "Configs/hovercraft_bidirectional_benchmark_street.yaml"],
}
CHECK_VARIANT = "denseSparseHysteresisStatic.250_rank"  # its Python results must cover exactly these problems

os.chdir(SRC)  # the original sources expect to run from here
sys.path.insert(0, str(SRC))
from utils import get_map, read_configs_from_pickle  # noqa: E402


def plain(x):
    """JSON-safe copy: tensors and numpy values become lists and floats."""
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def split_result_name(filename):
    """(key, variant) of a result file, parsed as the plotting code does."""
    if not filename.endswith(".pkl"):
        return None, None
    parts = filename[:-4].split("_")
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].isdigit() and parts[i + 1].isdigit():
            return "_".join(parts[: i + 2]), "_".join(parts[i + 2:])
    return None, None


def select(yml):
    """benchmark()'s selection, unchanged: yields (map_name, resolution, i, experiment_info)."""
    pkl = read_configs_from_pickle(yml["pkl_file"])
    use, max_cases = yml["use_resolution_list"], yml["max_cases"]
    case_count = np.zeros(len(use))
    for (map_name, resolution) in pkl:
        if resolution not in use:
            continue
        for i, info in enumerate(pkl[(map_name, resolution)]["configs"]):
            case_count[use.index(resolution)] += 1
            distance = np.linalg.norm(np.array(info["start"][:2]) - np.array(info["goal"][:2]))
            if "min_distance" in info and distance < info["min_distance"]:
                continue
            if case_count[use.index(resolution)] > max_cases:
                continue
            yield map_name, resolution, i, info


for model, ymls in CONFIGS.items():
    problems, maps_dir = [], OUT / "maps" / model
    maps_dir.mkdir(parents=True, exist_ok=True)
    for yml_path in ymls:
        yml = yaml.safe_load(open(yml_path))
        search_res = yml["search_res"]
        keys = []
        for map_name, resolution, i, info in select(yml):
            # process_single_map's file key: {map_name}_{i}_{res_index}_{search_res_index}
            key = f"{map_name}_{i}_{int(resolution * 100)}_{int(search_res * 100)}"
            keys.append(key)
            map_file = maps_dir / (map_name + ".npz")
            if not map_file.exists():
                bitmap = get_map(map_name, map_dir=yml["map_dir"], map_size=info["map_size"], node_info=info["node_info"])
                np.savez_compressed(map_file, bitmap=np.asarray(bitmap, dtype=np.float32))
            problems.append({
                "key": key, "config": yml_path, "results_dir": yml["results_dir"], "map": map_name,
                "resolution": resolution,  # the pickle key's resolution: the anchor cell size
                "start": plain(info["start"]), "goal": plain(info["goal"]), "epsilon": plain(info["epsilon"]),
                "search_res": search_res, "division_factor": plain(info["division_factor"]),
                "map_size": plain(info["map_size"]), "max_expansions": yml["max_expansions"],
                "max_level": yml["max_level"], "node_info": plain(info["node_info"]),
            })
        # the Python results of CHECK_VARIANT must be exactly these problems
        done = {k for k, v in map(split_result_name, os.listdir(yml["results_dir"])) if v == CHECK_VARIANT}
        assert set(keys) == done, (yml_path, len(keys), len(done), sorted(set(keys) ^ done)[:5])
        print(f"{yml_path}: {len(keys)} problems, matching the Python results")
    (OUT / "problems").mkdir(exist_ok=True)
    json.dump(problems, open(OUT / "problems" / f"{model}.json", "w"), indent=1)
    print(f"{model}: {len(problems)} problems, {len(list(maps_dir.iterdir()))} maps")
