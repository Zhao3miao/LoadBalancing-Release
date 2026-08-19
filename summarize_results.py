import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ENVIRONMENT_ORDER = ("synthetic", "real")
PROTOCOL_ORDER = ("data_independent", "source", "target20", "target100")
SCENARIO_ORDER = (
    "BS1_right_BS3_left",
    "BS1_right_BS2_loiter_BS3_left",
    "BS1_right_BS2_right_BS3_left",
)
SCENARIO_LABELS = {
    "BS1_right_BS3_left": "Scenario C",
    "BS1_right_BS2_loiter_BS3_left": "Scenario D",
    "BS1_right_BS2_right_BS3_left": "Scenario E",
}
PROTOCOL_LABELS = {
    "data_independent": "Data-independent",
    "source": "Source",
    "target20": "+20%",
    "target100": "+100%",
}
METHOD_LABELS = {
    "fixed_cio": "Fixed-CIO",
    "random_action": "Random",
    "greedy": "Greedy",
    "mlp_sac": "MLP-SAC",
    "gru_sac": "GRU-SAC",
    "transformer_sac": "Transformer-SAC",
    "bipartite_gnn_sac": "GNN-SAC",
    "cql": "CQL",
    "td3bc": "TD3+BC",
    "structured_sac": "SG-SAC",
    "structured_sac_local_only": "Local-only",
    "structured_sac_global_only": "Global-only",
    "structured_sac_h2": "SG-SAC (H=2)",
    "structured_sac_h5": "SG-SAC (H=5)",
    "structured_sac_h10": "SG-SAC (H=10)",
}
MAIN_STATIC_METHODS = ("fixed_cio", "random_action", "greedy")
MAIN_LEARNING_METHODS = (
    "mlp_sac",
    "gru_sac",
    "transformer_sac",
    "bipartite_gnn_sac",
    "cql",
    "td3bc",
    "structured_sac",
)
METHOD_ORDER = MAIN_STATIC_METHODS + MAIN_LEARNING_METHODS + (
    "structured_sac_local_only",
    "structured_sac_global_only",
    "structured_sac_h2",
    "structured_sac_h5",
    "structured_sac_h10",
)
EXPECTED_SEEDS = (42, 233, 666)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize all evaluation results and render main tables."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        help="Root containing the experiments directory (default: results).",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=20000,
        help="Checkpoint step used for learned methods (default: 20000).",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("results/summary/all_results.csv"),
        help="Output path for the aggregate CSV.",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=Path("results/summary/main_experiment_tables.md"),
        help="Output path for the two main Markdown tables.",
    )
    return parser.parse_args()


def order_index(value, ordered_values):
    try:
        return ordered_values.index(value)
    except ValueError:
        return len(ordered_values)


def expected_seeds(method):
    return (42,) if method == "fixed_cio" else EXPECTED_SEEDS


def discover_records(results_root, step):
    experiments_root = results_root / "experiments"
    if not experiments_root.is_dir():
        raise FileNotFoundError(
            "Experiment directory does not exist: {}".format(experiments_root)
        )

    filenames = {"evaluation_step_{}.json".format(step), "evaluation.json"}
    records = []
    seen = set()
    for path in sorted(experiments_root.glob("*/*/seed_*/*/*/*.json")):
        if path.name not in filenames:
            continue
        relative = path.relative_to(experiments_root)
        if len(relative.parts) != 6:
            continue
        environment, method, seed_part, protocol, scenario, _ = relative.parts
        if not seed_part.startswith("seed_"):
            continue
        if path.name == "evaluation.json" and protocol != "data_independent":
            continue
        if path.name != "evaluation.json" and protocol == "data_independent":
            continue

        try:
            seed = int(seed_part[len("seed_") :])
        except ValueError:
            continue
        key = (environment, method, seed, protocol, scenario)
        if key in seen:
            raise ValueError("Duplicate result for {}: {}".format(key, path))

        data = json.loads(path.read_text(encoding="utf-8"))
        if "mean_reward" not in data:
            raise KeyError("mean_reward is missing from {}".format(path))
        reward = float(data["mean_reward"])
        if not math.isfinite(reward):
            raise ValueError("Non-finite mean_reward in {}".format(path))
        seen.add(key)
        records.append(
            {
                "environment": environment,
                "method": method,
                "seed": seed,
                "protocol": protocol,
                "scenario": scenario,
                "mean_reward": reward,
                "path": path.as_posix(),
            }
        )

    if not records:
        raise RuntimeError("No evaluation results found under {}".format(experiments_root))
    return records


def aggregate_records(records):
    grouped = defaultdict(list)
    for record in records:
        key = (
            record["environment"],
            record["protocol"],
            record["method"],
            record["scenario"],
        )
        grouped[key].append(record)

    rows = []
    for (environment, protocol, method, scenario), entries in grouped.items():
        entries.sort(key=lambda item: item["seed"])
        seeds = [entry["seed"] for entry in entries]
        rewards = [entry["mean_reward"] for entry in entries]
        expected = expected_seeds(method)
        missing = [seed for seed in expected if seed not in seeds]
        mean_reward = sum(rewards) / len(rewards)
        std_reward = statistics.pstdev(rewards)
        rows.append(
            {
                "environment": environment,
                "protocol_id": protocol,
                "protocol": PROTOCOL_LABELS.get(protocol, protocol),
                "method_id": method,
                "method": METHOD_LABELS.get(method, method),
                "scenario_id": scenario,
                "scenario": SCENARIO_LABELS.get(scenario, scenario),
                "seed_count": len(seeds),
                "expected_seed_count": len(expected),
                "seeds": ";".join(str(seed) for seed in seeds),
                "missing_seeds": ";".join(str(seed) for seed in missing),
                "complete": not missing,
                "mean_reward": mean_reward,
                "std_reward": std_reward,
                "episodic_cost_mean": -mean_reward,
                "episodic_cost_std": std_reward,
                "result_files": ";".join(entry["path"] for entry in entries),
            }
        )

    rows.sort(
        key=lambda row: (
            order_index(row["environment"], ENVIRONMENT_ORDER),
            order_index(row["protocol_id"], PROTOCOL_ORDER),
            order_index(row["method_id"], METHOD_ORDER),
            row["method_id"],
            order_index(row["scenario_id"], SCENARIO_ORDER),
            row["scenario_id"],
        )
    )
    return rows


def write_csv(rows, output_path):
    fieldnames = (
        "environment",
        "protocol_id",
        "protocol",
        "method_id",
        "method",
        "scenario_id",
        "scenario",
        "seed_count",
        "expected_seed_count",
        "seeds",
        "missing_seeds",
        "complete",
        "mean_reward",
        "std_reward",
        "episodic_cost_mean",
        "episodic_cost_std",
        "result_files",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serialized = dict(row)
            for field in (
                "mean_reward",
                "std_reward",
                "episodic_cost_mean",
                "episodic_cost_std",
            ):
                serialized[field] = "{:.6f}".format(row[field])
            writer.writerow(serialized)


def format_cost(row, bold=False):
    if row is None:
        return "—"
    mean = row["episodic_cost_mean"]
    std = row["episodic_cost_std"]
    if row["method_id"] == "fixed_cio":
        value = "{:.2f}".format(mean)
    else:
        value = "{:.2f}\\pm{:.2f}".format(mean, std)
    if bold:
        value = "\\mathbf{{{}}}".format(value)
    return "${}$".format(value)


def render_environment_table(environment, rows):
    lookup = {
        (row["protocol_id"], row["method_id"], row["scenario_id"]): row
        for row in rows
        if row["environment"] == environment
    }
    best = {}
    for protocol in ("source", "target20", "target100"):
        for scenario in SCENARIO_ORDER:
            candidates = [
                lookup.get((protocol, method, scenario))
                for method in MAIN_LEARNING_METHODS
            ]
            candidates = [row for row in candidates if row is not None]
            if candidates:
                best[(protocol, scenario)] = min(
                    row["episodic_cost_mean"] for row in candidates
                )

    lines = [
        "| Data | Method | Scenario C | Scenario D | Scenario E |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for method in MAIN_STATIC_METHODS:
        cells = [
            format_cost(lookup.get(("data_independent", method, scenario)))
            for scenario in SCENARIO_ORDER
        ]
        if any(cell != "—" for cell in cells):
            lines.append(
                "| Data-independent | {} | {} |".format(
                    METHOD_LABELS[method], " | ".join(cells)
                )
            )

    for protocol in ("source", "target20", "target100"):
        for method in MAIN_LEARNING_METHODS:
            result_rows = [
                lookup.get((protocol, method, scenario))
                for scenario in SCENARIO_ORDER
            ]
            if not any(row is not None for row in result_rows):
                continue
            cells = []
            for scenario, row in zip(SCENARIO_ORDER, result_rows):
                is_best = (
                    row is not None
                    and math.isclose(
                        row["episodic_cost_mean"],
                        best[(protocol, scenario)],
                        rel_tol=0.0,
                        abs_tol=1e-12,
                    )
                )
                cells.append(format_cost(row, bold=is_best))
            lines.append(
                "| {} | {} | {} |".format(
                    PROTOCOL_LABELS[protocol],
                    METHOD_LABELS[method],
                    " | ".join(cells),
                )
            )
    return lines


def write_markdown(rows, output_path, step):
    lines = [
        "# Main Experiment Results",
        "",
        "Results use the {}-step checkpoint. Values are episodic cost "
        "(negated reward), reported as across-seed mean $\\pm$ population "
        "standard deviation; lower is better. Fixed-CIO is deterministic and "
        "is evaluated once. Bold values denote the best learning method within "
        "each data protocol and scenario.".format(step),
        "",
        "## Synthetic Scenarios",
        "",
    ]
    lines.extend(render_environment_table("synthetic", rows))
    lines.extend(["", "## Realistic Map-Based Scenarios", ""])
    lines.extend(render_environment_table("real", rows))
    lines.append("")

    incomplete = [
        row
        for row in rows
        if not row["complete"]
        and row["method_id"] in MAIN_STATIC_METHODS + MAIN_LEARNING_METHODS
        and row["scenario_id"] in SCENARIO_ORDER
    ]
    if incomplete:
        lines.extend(["## Incomplete Main-Experiment Entries", ""])
        for row in incomplete:
            lines.append(
                "- {}/{}/{}/{}: missing seeds {}".format(
                    row["environment"],
                    row["protocol_id"],
                    row["method_id"],
                    row["scenario_id"],
                    row["missing_seeds"],
                )
            )
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    records = discover_records(args.results_root, args.step)
    rows = aggregate_records(records)
    write_csv(rows, args.csv_output)
    write_markdown(rows, args.markdown_output, args.step)
    print(
        "Summarized {} evaluation files into {} rows.".format(
            len(records), len(rows)
        )
    )
    print("CSV: {}".format(args.csv_output))
    print("Markdown: {}".format(args.markdown_output))


if __name__ == "__main__":
    main()
