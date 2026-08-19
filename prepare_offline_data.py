import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from common.offline_datasets import npz_row_count, target_dataset_role


def stable_scenario_seed(seed, scenario):
    digest = hashlib.sha256("{}:{}".format(seed, scenario).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def link_or_copy(source, destination):
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        return "reused"
    if destination.exists():
        destination.unlink()
    try:
        os.link(str(source), str(destination))
        return "hard-linked"
    except OSError:
        shutil.copy2(str(source), str(destination))
        return "copied"


def select_ids(environment_ids, ratio, mode, seed, scenario):
    environment_ids = np.sort(environment_ids.astype(np.int64))
    selected_count = max(1, int(round(len(environment_ids) * ratio)))
    selected_count = min(selected_count, len(environment_ids))
    if mode == "fixed":
        selected = environment_ids[:selected_count]
    elif mode == "random":
        rng = np.random.RandomState(stable_scenario_seed(seed, scenario))
        selected = rng.choice(environment_ids, size=selected_count, replace=False)
    else:
        raise ValueError("mode must be 'fixed' or 'random'.")
    return np.sort(selected)


def filter_environment_rows(source, destination, seed, ratio, mode, scenario):
    with np.load(str(source), allow_pickle=False) as data:
        if "scenario_file_index" not in data.files:
            raise ValueError(
                "{} has no scenario_file_index; complete environments cannot "
                "be selected.".format(source)
            )
        environment_ids = np.unique(data["scenario_file_index"])
        if len(environment_ids) == 0:
            raise ValueError("No environments found in {}.".format(source))

        selected_ids = select_ids(environment_ids, ratio, mode, seed, scenario)
        row_mask = np.isin(data["scenario_file_index"], selected_ids)
        row_count = len(data["scenario_file_index"])
        output = {}
        for key in data.files:
            value = data[key]
            if value.ndim > 0 and value.shape[0] == row_count:
                output[key] = value[row_mask]
            else:
                output[key] = value

        output["selected_scenario_file_indices"] = selected_ids
        output["target_environment_ratio"] = np.array(ratio, dtype=np.float32)
        output["target_environment_seed"] = np.array(seed, dtype=np.int64)
        output["target_environment_mode"] = np.array(mode)

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(destination), **output)
    return selected_ids, int(row_mask.sum()), row_count


def data_path(root, scenario, seed, data_subdir):
    return (
        Path(root)
        / scenario
        / "seed_{}".format(seed)
        / data_subdir
        / "data.npz"
    )


def default_manifest_path(output_root, seed, data_subdir):
    return (
        Path(output_root)
        / "_manifests"
        / "seed_{}".format(seed)
        / data_subdir
        / "dataset_manifest.json"
    )


def _dataset_entry(scenario, path, selected_ids=None):
    entry = {
        "scenario": scenario,
        "path": str(Path(path).resolve()),
        "rows": npz_row_count(str(path)),
    }
    if selected_ids is not None:
        entry["selected_environment_indices"] = [
            int(value) for value in selected_ids
        ]
    return entry


def prepare_datasets(
    source_root,
    output_root,
    seed,
    data_subdir,
    target_ratio,
    mode,
    train_scenarios,
    test_scenarios,
    manifest_path=None,
):
    """Materialise datasets and return the complete preparation manifest."""
    if not 0.0 < target_ratio <= 1.0:
        raise ValueError("target_ratio must be in (0, 1].")

    source_root = Path(source_root)
    output_root = Path(output_root)
    source_entries = []
    target_subset_entries = []
    target_full_entries = []

    for scenario in train_scenarios:
        source = data_path(source_root, scenario, seed, data_subdir)
        destination = data_path(output_root, scenario, seed, data_subdir)
        if not source.exists():
            raise FileNotFoundError(str(source))
        operation = link_or_copy(source, destination)
        print("{} source data: {} -> {}".format(operation, scenario, destination))
        source_entries.append(_dataset_entry(scenario, destination))

    for scenario in test_scenarios:
        source = data_path(source_root, scenario, seed, data_subdir)
        destination = data_path(output_root, scenario, seed, data_subdir)
        if not source.exists():
            raise FileNotFoundError(str(source))
        selected, used_rows, total_rows = filter_environment_rows(
            source, destination, seed, target_ratio, mode, scenario
        )
        print(
            "[{}] target environments for {}: {} ({} / {} rows) -> {}".format(
                mode,
                scenario,
                selected.tolist(),
                used_rows,
                total_rows,
                destination,
            )
        )
        target_subset_entries.append(
            _dataset_entry(scenario, destination, selected_ids=selected)
        )
        target_full_entries.append(_dataset_entry(scenario, source))

    subset_role = target_dataset_role(target_ratio)
    datasets = {
        "source": {"role": "source", "items": source_entries},
        "target100": {"role": "target100", "items": target_full_entries},
    }
    if subset_role == "target100":
        datasets["target100"] = {
            "role": "target100",
            "items": target_subset_entries,
        }
    else:
        datasets[subset_role] = {
            "role": subset_role,
            "items": target_subset_entries,
        }

    manifest = {
        "schema_version": 1,
        "ratio_order": ["source", "target"],
        "preparation": {
            "mode": mode,
            "seed": int(seed),
            "data_subdir": data_subdir,
            "target_support_fraction": float(target_ratio),
            "source_root": str(source_root.resolve()),
            "output_root": str(output_root.resolve()),
        },
        "datasets": datasets,
    }

    destination = (
        Path(manifest_path)
        if manifest_path is not None
        else default_manifest_path(output_root, seed, data_subdir)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("Wrote dataset manifest: {}".format(destination))
    return manifest, destination


def build_parser():
    parser = argparse.ArgumentParser(
        description="Prepare source/target offline datasets and a manifest."
    )
    parser.add_argument("--mode", choices=["fixed", "random"], required=True)
    parser.add_argument("--source_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data_subdir", default="traj_64")
    parser.add_argument("--target_ratio", type=float, default=0.2)
    parser.add_argument("--train_scenarios", nargs="+", required=True)
    parser.add_argument("--test_scenarios", nargs="+", required=True)
    parser.add_argument(
        "--manifest_path",
        default=None,
        help="Optional explicit output path for dataset_manifest.json.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    prepare_datasets(
        source_root=args.source_root,
        output_root=args.output_root,
        seed=args.seed,
        data_subdir=args.data_subdir,
        target_ratio=args.target_ratio,
        mode=args.mode,
        train_scenarios=args.train_scenarios,
        test_scenarios=args.test_scenarios,
        manifest_path=args.manifest_path,
    )


if __name__ == "__main__":
    main()
