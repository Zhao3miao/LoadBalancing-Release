from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ENVIRONMENTS = (
    ("synthetic", "Synthetic"),
    ("real", "Realistic Map-Based"),
)

METHODS: Mapping[str, str] = {
    "mlp_sac": "MLP-SAC",
    "gru_sac": "GRU-SAC",
    "transformer_sac": "TF-SAC",
    "bipartite_gnn_sac": "GNN-SAC",
    "structured_sac": "SG-SAC",
    "cql": "CQL",
    "td3bc": "TD3+BC",
}

SCENARIOS = (
    "BS1_right_BS2_loiter_BS3_left",
    "BS1_right_BS2_right_BS3_left",
    "BS1_right_BS3_left",
)

CHECKPOINTS = np.arange(5_000, 50_001, 5_000, dtype=int)

COLORS = {
    "mlp_sac": "#0072B2",
    "gru_sac": "#56B4E9",
    "transformer_sac": "#009E73",
    "bipartite_gnn_sac": "#CC79A7",
    "structured_sac": "#D55E00",
    "cql": "#E69F00",
    "td3bc": "#666666",
}

SEED_PATTERN = re.compile(r"seed_(\d+)$")


def configure_matplotlib() -> None:
    """Apply a clean Times New Roman style."""

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.7,
            "axes.labelsize": 9.4,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.1,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def register_font_directory(font_dir: Optional[Path]) -> None:
    """Register external font files for systems without Times New Roman."""

    if font_dir is not None:
        if not font_dir.is_dir():
            raise FileNotFoundError(f"Font directory does not exist: {font_dir}")
        font_files = []
        for pattern in ("*.ttf", "*.otf", "*.ttc"):
            font_files.extend(font_dir.glob(pattern))
        if not font_files:
            raise FileNotFoundError(f"No font files found under {font_dir}")
        for font_file in font_files:
            font_manager.fontManager.addfont(str(font_file))

    available = {font.name for font in font_manager.fontManager.ttflist}
    if "Times New Roman" not in available:
        raise RuntimeError(
            "Times New Roman is unavailable. Install it or pass --font-dir."
        )


def read_mean_reward(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation result: {path}")
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if "mean_reward" not in payload:
        raise KeyError(f"mean_reward is absent from {path}")
    value = float(payload["mean_reward"])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite mean_reward in {path}: {value}")
    return value


def discover_seeds(results_root: Path) -> List[int]:
    """Discover and validate the shared seed set across all method folders."""

    shared: Optional[Set[int]] = None
    for environment, _ in ENVIRONMENTS:
        for method in METHODS:
            method_dir = results_root / environment / method
            seeds = set()
            for path in method_dir.glob("seed_*"):
                match = SEED_PATTERN.fullmatch(path.name)
                if match and path.is_dir():
                    seeds.add(int(match.group(1)))
            if not seeds:
                raise FileNotFoundError(f"No seed directories found under {method_dir}")
            shared = seeds if shared is None else shared & seeds

    if not shared:
        raise ValueError("The methods do not share a complete seed set")
    if len(shared) != 3:
        raise ValueError(f"Expected three shared seeds, found {sorted(shared)}")
    return sorted(shared)


def aggregate_curve(
    results_root: Path,
    environment: str,
    method: str,
    seeds: Sequence[int],
) -> np.ndarray:
    """Aggregate scenarios within seeds, then aggregate across seeds."""

    means: List[float] = []
    for checkpoint in CHECKPOINTS:
        per_seed: List[float] = []
        for seed in seeds:
            scenario_rewards = []
            for scenario in SCENARIOS:
                result_path = (
                    results_root
                    / environment
                    / method
                    / f"seed_{seed}"
                    / "source"
                    / scenario
                    / f"evaluation_step_{checkpoint}.json"
                )
                scenario_rewards.append(read_mean_reward(result_path))
            per_seed.append(float(np.mean(scenario_rewards)))

        means.append(float(np.mean(per_seed)))

    return np.asarray(means)


def load_results(
    results_root: Path,
) -> Tuple[List[int], Dict[str, Dict[str, np.ndarray]]]:
    seeds = discover_seeds(results_root)
    results: Dict[str, Dict[str, np.ndarray]] = {}
    for environment, _ in ENVIRONMENTS:
        results[environment] = {
            method: aggregate_curve(results_root, environment, method, seeds)
            for method in METHODS
        }
    return seeds, results


def padded_limits(
    environment_results: Mapping[str, np.ndarray],
) -> Tuple[float, float]:
    lower = min(float(np.min(mean)) for mean in environment_results.values())
    upper = max(float(np.max(mean)) for mean in environment_results.values())
    padding = max((upper - lower) * 0.055, 0.75)
    return lower - padding, upper + padding


def plot_panel(
    ax: plt.Axes,
    environment: str,
    title: str,
    panel_label: str,
    results: Mapping[str, np.ndarray],
) -> None:
    x = CHECKPOINTS / 1_000
    for method, label in METHODS.items():
        mean = results[method]
        ax.plot(
            x,
            mean,
            label=label,
            color=COLORS[method],
            linestyle="-",
            linewidth=1.55,
            zorder=2,
        )

    ax.set_title(f"({panel_label}) {title}", loc="left", fontweight="bold")
    ax.set_xlabel(r"Gradient Updates ($\times 10^3$)")
    ax.set_xticks(x)
    ax.set_xlim(3.5, 51.5)
    ax.set_ylim(*padded_limits(results))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_figure(
    results: Mapping[str, Mapping[str, np.ndarray]],
) -> plt.Figure:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.35))
    for ax, (environment, title), panel_label in zip(
        axes, ENVIRONMENTS, ("a", "b")
    ):
        plot_panel(ax, environment, title, panel_label, results[environment])

    fig.supylabel("Mean Episodic Reward", x=0.012, fontsize=9.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=4,
        frameon=False,
        handlelength=2.6,
        columnspacing=1.35,
    )
    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.17, top=0.78, wspace=0.24)
    return fig


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Plot source-only 50k training dynamics for all methods."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=repo_root / "results" / "source_only_convergence_50k" / "experiments",
        help="Root containing synthetic/ and real/ convergence results.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path(__file__).resolve().parent / "source_only_training_dynamics",
        help="Output path without an extension.",
    )
    parser.add_argument(
        "--font-dir",
        type=Path,
        default=None,
        help="Optional directory containing Times New Roman font files.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive preview after saving.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    register_font_directory(args.font_dir.resolve() if args.font_dir else None)
    seeds, results = load_results(results_root)
    fig = build_figure(results)
    output_path = output_prefix.with_suffix(".png")
    fig.savefig(output_path, facecolor="white")

    print(f"Loaded {len(seeds)} seeds from {results_root}")
    print(output_path)

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
