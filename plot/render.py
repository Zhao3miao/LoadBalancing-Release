from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.mobility_history import MobilityHistoryObservationAdapter
from common.mdp_config import apply_mdp_overrides
from common.structured_sac_agent import StructuredSACAgent


DEFAULT_SCENARIO = "BS1_right_BS2_right_BS3_left"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render synthetic and realistic MLB episodes controlled by SG-SAC."
    )
    parser.add_argument(
        "--environment",
        choices=("all", "synthetic", "real"),
        default="all",
    )
    parser.add_argument("--scenario-name", default=DEFAULT_SCENARIO)
    parser.add_argument("--scenario-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protocol", default="target20")
    parser.add_argument("--checkpoint-step", type=int, default=20000)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "experiments",
    )
    parser.add_argument(
        "--synthetic-output",
        type=Path,
        default=PROJECT_ROOT / "plot" / "synthetic_animation.gif",
    )
    parser.add_argument(
        "--real-output",
        type=Path,
        default=PROJECT_ROOT / "plot" / "real_animation.gif",
    )
    args = parser.parse_args()
    if args.scenario_index < 0:
        parser.error("--scenario-index must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.checkpoint_step <= 0:
        parser.error("--checkpoint-step must be positive")
    if args.frame_stride <= 0:
        parser.error("--frame-stride must be positive")
    return args


def scenario_path(environment: str, args: argparse.Namespace) -> Path:
    directory = (
        PROJECT_ROOT
        / f"{environment}_scenarios"
        / "scenarios"
        / args.scenario_name
    )
    paths = sorted(directory.glob("*.yaml"))
    if not paths:
        raise FileNotFoundError(f"No scenario YAML files found in {directory}")
    if args.scenario_index >= len(paths):
        raise IndexError(
            f"Scenario index {args.scenario_index} is outside 0..{len(paths) - 1}"
        )
    return paths[args.scenario_index]


def experiment_directory(environment: str, args: argparse.Namespace) -> Path:
    return (
        args.results_root.resolve()
        / environment
        / "structured_sac"
        / f"seed_{args.seed}"
        / args.protocol
        / args.scenario_name
    )


def load_normalization(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(str(path), allow_pickle=False) as data:
        if "mean" in data.files and "std" in data.files:
            return np.asarray(data["mean"]), np.asarray(data["std"])
        if "obs_mean" in data.files and "obs_std" in data.files:
            return np.asarray(data["obs_mean"]), np.asarray(data["obs_std"])
    raise ValueError(f"Unsupported normalization file: {path}")


def load_model_configuration(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        configuration = json.load(handle)
    required = (
        "hidden_size",
        "history_len",
        "embedding_dim",
        "num_heads",
        "feedforward_dim",
        "representation_variant",
    )
    missing = [key for key in required if key not in configuration]
    if missing:
        raise ValueError(f"Missing model configuration keys in {path}: {missing}")
    return configuration


def build_agent(
    observation_dim: int,
    action_dim: int,
    configuration: dict[str, object],
) -> StructuredSACAgent:
    configured_observation_dim = configuration.get("base_obs_dim")
    if configured_observation_dim is not None and int(configured_observation_dim) != observation_dim:
        raise ValueError(
            f"Model expects observation dimension {configured_observation_dim}, "
            f"but the environment provides {observation_dim}"
        )
    return StructuredSACAgent(
        base_obs_dim=observation_dim,
        action_dim=action_dim,
        batch_size=256,
        max_size=10000,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        hidden_size=int(configuration["hidden_size"]),
        history_len=int(configuration["history_len"]),
        embedding_dim=int(configuration["embedding_dim"]),
        num_heads=int(configuration["num_heads"]),
        feedforward_dim=int(configuration["feedforward_dim"]),
        representation_variant=str(configuration["representation_variant"]),
    )


def load_environment(
    environment: str,
    output_path: Path,
    args: argparse.Namespace,
):
    with scenario_path(environment, args).open("r", encoding="utf-8") as handle:
        configuration = apply_mdp_overrides(yaml.safe_load(handle), args)
    configuration["save_animation_path"] = str(output_path.resolve())
    if environment == "real":
        from env.cio_load_balancing_env_real import CIOLoadBalancingEnv

        configuration["osm_file_path"] = str(
            PROJECT_ROOT / "real_scenarios" / "sdnu.osm"
        )
    else:
        from env.cio_load_balancing_env import CIOLoadBalancingEnv

    return CIOLoadBalancingEnv(configuration)


def render_episode(
    environment: str,
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    directory = experiment_directory(environment, args)
    checkpoint_path = (
        directory / "model" / f"model_step_{args.checkpoint_step}.ckpt"
    )
    normalization_path = directory / "normalization_params.npz"
    configuration_path = directory / "model_config.json"
    required_paths = (checkpoint_path, normalization_path, configuration_path)
    missing = [path for path in required_paths if not path.is_file()]
    if missing:
        formatted = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing SG-SAC artifacts:\n{formatted}")

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    env = load_environment(environment, output_path, args)
    observation, _ = env.reset()
    observation_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.shape[0])
    model_configuration = load_model_configuration(configuration_path)
    agent = build_agent(observation_dim, action_dim, model_configuration)
    agent.restore(str(checkpoint_path))
    observation_mean, observation_std = load_normalization(normalization_path)
    adapter = MobilityHistoryObservationAdapter(
        obs_mean=observation_mean,
        obs_std=observation_std,
        base_obs_dim=observation_dim,
        action_dim=action_dim,
        history_len=int(model_configuration["history_len"]),
    )
    adapter.reset()

    env.render(mode="rgb_array")
    done = False
    while not done:
        action = agent.predict(adapter.transform(observation))
        observation, _, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        if env.current_time % args.frame_stride == 0 or done:
            env.render(mode="rgb_array")
    env.close()
    print(output_path)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    environments = (
        ("synthetic", "real") if args.environment == "all" else (args.environment,)
    )
    for environment in environments:
        output_path = (
            args.synthetic_output if environment == "synthetic" else args.real_output
        )
        render_episode(environment, output_path, args)


if __name__ == "__main__":
    main()
