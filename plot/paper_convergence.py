"""Render the two paper convergence figures from the aggregate CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ENVIRONMENTS = (("synthetic_gm", "Synthetic"), ("real", "Map-based"))
STEPS = (2000, 4000, 6000, 8000, 10000)
MAIN = (
    ("sg_sac", "SG-SAC", "#172c46", "-", "o"),
    ("set_bc", "Set-BC", "#00846e", "-.", "^"),
    ("set_iql", "Set-IQL", "#0072b2", "--", "D"),
    ("set_awac", "Set-AWAC", "#bb4b00", "-", "s"),
    ("set_cql", "Set-CQL", "#9566a8", ":", "v"),
    ("set_td3bc", "Set-TD3+BC", "#936e00", (0, (5, 2, 1, 2)), "P"),
)
HISTORY = (
    ("h1", r"$H=1$", "#ad5731", "--", "s"),
    ("h3", r"$H=3$", "#0072b2", "-.", "^"),
    ("h5", r"$H=5$", "#172c46", "-", "o"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", choices=("main", "history"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.summary.open(newline="", encoding="utf-8") as file:
        records = {(r["experiment"], r["environment"], r["method"], r["variant"], r["scene"], int(r["step"])): r
                   for r in csv.DictReader(file)}

    plt.style.use(Path(__file__).with_name("paper.mplstyle"))
    fig, axes = plt.subplots(2, 3, figsize=(10.25, 4.95), sharex=True)
    x = np.asarray(STEPS) / 1000
    specs = HISTORY if args.figure == "history" else MAIN
    for row, (env, env_label) in enumerate(ENVIRONMENTS):
        for column, scene in enumerate("CDE"):
            ax = axes[row, column]
            for name, label, color, line, marker in specs:
                group, method, variant = ("history_sweep", "sg_sac", name) if args.figure == "history" else (
                    "main", name, "default")
                series = [records[group, env, method, variant, scene, step] for step in STEPS]
                if any(int(cell["count"]) != 5 or not cell["ci95"] for cell in series):
                    raise ValueError(f"Incomplete five-seed series: {group}/{env}/{method}/{variant}/{scene}")
                mean = np.array([float(r["mean_cost"]) for r in series])
                ci = np.array([float(r["ci95"]) for r in series])
                ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.10, linewidth=0)
                ax.plot(x, mean, label=label, color=color, linestyle=line, marker=marker,
                        markersize=4.8, markerfacecolor="white")
            ax.set_xticks(x)
            if row == 0:
                ax.set_title(f"Scene {scene}")
            if column == 0:
                ax.set_ylabel(env_label + "\nepisodic cost")
    axes[1, 1].set_xlabel("Training steps (thousands)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(specs), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
