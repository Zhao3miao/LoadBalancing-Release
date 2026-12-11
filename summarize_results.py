"""Summarize the paper result layout using episode costs and paired seed groups."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from data.dataset import TARGET_FAMILIES


SCENES = dict(zip(TARGET_FAMILIES, "CDE"))
SEEDS = (42, 233, 666, 888, 999)
T95 = 2.7764451051977987


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_for(parts):
    group = parts[0]
    if group in ("main", "ablations", "target_finetune"):
        env, method = parts[1:3]
        return group, env, method, "/".join(parts[4:]) or "default"
    experiment, variant, env, method = parts[:4]
    return experiment, env, method, variant


def safe_reference(root, path):
    target = (root / read(path)["path_from_results_root"]).resolve()
    if root not in target.parents:
        raise ValueError(f"Archive reference escapes the result directory: {path}")
    return target


def collect(root):
    keys = set()
    records = []

    def add(group, env, method, variant, seed, step, report):
        costs = defaultdict(list)
        for episode in report["episodes"]:
            costs[SCENES[episode["scene"]]].append(float(episode["cost"]))
        values = {scene: mean(entries) for scene, entries in costs.items()}
        values["average"] = mean(values.values())
        for scene, cost in values.items():
            key = (group, env, method, variant, step, scene, seed)
            if key in keys:
                raise ValueError(f"Duplicate evaluation: {key}")
            keys.add(key)
            records.append(dict(experiment=group, environment=env, method=method, variant=variant,
                                step=step, scene=scene, seed=seed, cost=cost))

    evaluation_groups = {"main", "ablations", "target_finetune", "history_sweep",
                         "source_scaling", "behavior_policy", "throughput"}
    for experiment in sorted(evaluation_groups):
        current = root / experiment
        evaluation_paths = [(p, p) for p in current.rglob("evaluation_step_*.json")]
        for path in current.rglob("reference.json"):
            origin = safe_reference(root, path)
            if not (origin / "complete.json").is_file():
                raise FileNotFoundError(origin)
            evaluation_paths.extend((path.with_name(p.name), p) for p in origin.glob("evaluation_step_*.json"))
        for logical, path in evaluation_paths:
            parts = logical.parent.relative_to(root).parts
            group, env, method, variant = group_for(parts)
            entry = read(path)
            seed_dir = next(part for part in parts if part.startswith("seed_"))
            add(group, env, method, variant, int(seed_dir[5:]), int(entry["step"]), entry["reports"]["actor"])
    for path in sorted((root / "main").glob("*/controllers/**/*.json")):
        entry = read(path)
        if "metrics" in entry:
            add("main", path.relative_to(root).parts[1], entry["method"], "default", int(entry["seed"]),
                0, entry["metrics"])
    for path in sorted((root / "behavior_policy").glob("*/*/controllers/seed_*/*.json")):
        entry = read(path)
        if "metrics" in entry:
            policy, env = path.relative_to(root).parts[1:3]
            add("behavior_policy", env, "controller", policy, int(entry["seed"]), 0, entry["metrics"])
    for path in sorted((root / "planning/learned_mpc").glob("*/seed_*/learned_mpc.json")):
        env, s = path.relative_to(root).parts[2:4]
        for method, report in read(path)["reports"].items():
            add("planning", env, method, "learned_mpc", int(s[5:]), 10000, report)
    for path in sorted((root / "throughput/evaluation").glob("seed_*.json")):
        for key, entry in read(path).items():
            if isinstance(entry, dict) and "metrics" in entry:
                phase, env, method = key.split("/")
                report = entry["metrics"]
                add("service_quality", env, method, phase, int(entry["seed"]), 10000, report)
    if not records:
        raise ValueError(f"No paper results in {root}")
    return records


def aggregate(records):
    batches = defaultdict(dict)
    columns = ("experiment", "environment", "method", "variant", "step", "scene")
    for row in records:
        entry = batches[tuple(row[key] for key in columns)]
        entry[row["seed"]] = row["cost"]
    for key, values in sorted(batches.items()):
        summary = dict(zip(columns, key))
        # Static is deterministic. Bound confidence intervals to the five-seed protocol.
        ci = T95 * stdev(values.values()) / len(SEEDS) ** 0.5 if set(values) == set(SEEDS) else ""
        yield dict(summary, mean_cost=mean(values.values()), ci95=ci,
                   seeds=" ".join(map(str, sorted(values))), count=len(values))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = collect(args.results_root.resolve())
    write_csv(args.output_dir / "seed_costs.csv", rows)
    write_csv(args.output_dir / "summary.csv", list(aggregate(rows)))


if __name__ == "__main__":
    main()
