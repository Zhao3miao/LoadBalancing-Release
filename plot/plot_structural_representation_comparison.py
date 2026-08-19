from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCENARIOS = ("Scenario C", "Scenario D", "Scenario E")
METHODS = ("MLP-SAC", "GRU-SAC", "Local-only", "Global-only", "SG-SAC")

RESULTS = {
    "Synthetic Scenarios": {
        "MLP-SAC": {"mean": [23.48, 29.04, 18.80], "std": [0.78, 0.32, 0.56]},
        "GRU-SAC": {"mean": [27.24, 29.17, 19.48], "std": [0.77, 0.71, 0.29]},
        "Local-only": {"mean": [21.77, 29.24, 18.39], "std": [0.46, 0.28, 0.56]},
        "Global-only": {"mean": [24.34, 28.33, 18.23], "std": [3.37, 0.49, 0.60]},
        "SG-SAC": {"mean": [22.28, 28.61, 18.20], "std": [0.95, 1.11, 0.72]},
    },
    "Realistic Map-Based Scenarios": {
        "MLP-SAC": {"mean": [21.12, 15.75, 14.93], "std": [0.84, 1.17, 0.14]},
        "GRU-SAC": {"mean": [25.14, 27.98, 36.35], "std": [3.03, 1.24, 2.33]},
        "Local-only": {"mean": [15.35, 13.77, 12.93], "std": [0.61, 2.61, 1.41]},
        "Global-only": {"mean": [15.67, 13.32, 13.15], "std": [0.72, 1.49, 4.41]},
        "SG-SAC": {"mean": [16.24, 10.76, 8.97], "std": [1.88, 1.53, 0.15]},
    },
}

STYLE = {
    "MLP-SAC": {"color": "#666666", "marker": "o", "filled": False},
    "GRU-SAC": {"color": "#A6A6A6", "marker": "D", "filled": False},
    "Local-only": {"color": "#E69F00", "marker": "s", "filled": True},
    "Global-only": {"color": "#009E73", "marker": "^", "filled": True},
    "SG-SAC": {"color": "#0072B2", "marker": "P", "filled": True},
}

OFFSETS = np.linspace(-0.24, 0.24, len(METHODS))
PANEL_LIMITS = {
    "Synthetic Scenarios": (16.3, 31.4),
    "Realistic Map-Based Scenarios": (5.8, 40.3),
}


def configure_matplotlib() -> None:
    """Apply a compact journal style."""

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.3,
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


def validate_results() -> None:
    expected_shape = (len(SCENARIOS),)
    for environment, methods in RESULTS.items():
        if tuple(methods) != METHODS:
            raise ValueError(f"Unexpected method order for {environment}: {tuple(methods)}")
        for method, statistics in methods.items():
            for key in ("mean", "std"):
                values = np.asarray(statistics[key], dtype=float)
                if values.shape != expected_shape:
                    raise ValueError(
                        f"{environment}/{method}/{key} has shape {values.shape}"
                    )
                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{environment}/{method}/{key} contains non-finite values"
                    )
            if np.any(np.asarray(statistics["std"], dtype=float) < 0.0):
                raise ValueError(f"Negative standard deviation for {environment}/{method}")


def plot_panel(ax: plt.Axes, environment: str, panel_label: str) -> None:
    centers = np.arange(len(SCENARIOS), dtype=float)

    for offset, method in zip(OFFSETS, METHODS):
        statistics = RESULTS[environment][method]
        means = np.asarray(statistics["mean"], dtype=float)
        stds = np.asarray(statistics["std"], dtype=float)
        style = STYLE[method]
        facecolor = style["color"] if style["filled"] else "white"

        ax.errorbar(
            centers + offset,
            means,
            yerr=stds,
            label=method,
            color=style["color"],
            marker=style["marker"],
            markerfacecolor=facecolor,
            markeredgecolor=style["color"],
            markeredgewidth=1.0,
            markersize=5.2 if method != "SG-SAC" else 6.0,
            linestyle="none",
            elinewidth=0.9,
            capsize=2.2,
            capthick=0.9,
            alpha=0.98,
            zorder=3,
        )

    ax.set_title(f"({panel_label}) {environment}", loc="left", fontweight="bold")
    ax.set_xticks(centers, SCENARIOS)
    ax.set_xlim(-0.52, len(SCENARIOS) - 0.48)
    ax.set_ylim(*PANEL_LIMITS[environment])
    ax.tick_params(axis="x", pad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def build_figure() -> plt.Figure:
    configure_matplotlib()
    validate_results()

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.15))
    plot_panel(axes[0], "Synthetic Scenarios", "a")
    plot_panel(axes[1], "Realistic Map-Based Scenarios", "b")

    fig.supylabel("Episodic Cost", x=0.012, fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=5,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.15,
    )
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.18, top=0.79, wspace=0.24)
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot structural representation variants under +20% target data."
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "structural_representation_comparison"
        ),
        help="Output path without an extension.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open an interactive preview after saving.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    fig = build_figure()
    output_path = output_prefix.with_suffix(".png")
    fig.savefig(output_path, facecolor="white")
    print(output_path)

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
