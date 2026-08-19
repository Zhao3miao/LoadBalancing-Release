import glob
import json
import os
from pathlib import Path

import numpy as np
import yaml
from parl.utils import logger

from common.mdp_config import add_mdp_override_args, apply_mdp_overrides
from common.offline_evaluation import (
    aggregate_evaluation,
    environment_class,
    episode_metric_means,
    unpack_reset,
    unpack_step,
)


def add_heuristic_evaluation_args(parser, default_results_dir):
    """Add the common command-line contract for non-learning baselines."""
    parser.add_argument("--env", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--results_dir", default=default_results_dir)
    parser.add_argument("--scenario_name", type=str, required=True)
    parser.add_argument("--output_filename", default="evaluation.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_scenarios",
        type=int,
        default=None,
        help="Optional cap on the number of YAML files, intended for smoke tests.",
    )
    add_mdp_override_args(parser)
    return parser


def scenario_paths(args, project_root):
    """Resolve the ordered scenario YAML files used by an evaluation."""
    scenario_dir = (
        Path(project_root)
        / "{}_scenarios".format(args.env)
        / "scenarios"
        / args.scenario_name
    )
    if not scenario_dir.exists():
        direct_path = Path(args.scenario_name)
        if direct_path.exists():
            scenario_dir = direct_path
        else:
            raise FileNotFoundError(
                "Scenario directory not found at {}".format(scenario_dir)
            )

    paths = sorted(glob.glob(os.path.join(str(scenario_dir), "*.yaml")))
    if not paths:
        raise FileNotFoundError("No .yaml files found in {}".format(scenario_dir))
    if args.max_scenarios is not None:
        if args.max_scenarios <= 0:
            raise ValueError("--max_scenarios must be positive")
        paths = paths[: args.max_scenarios]
    return paths


def result_path(args, project_root):
    """Return the result path using the same directory convention as RL methods."""
    return (
        Path(project_root)
        / "{}_scenarios".format(args.env)
        / args.results_dir
        / args.scenario_name
        / args.output_filename
    )


def load_config(config_path, args):
    with open(config_path, "r", encoding="utf-8") as handle:
        return apply_mdp_overrides(yaml.safe_load(handle), args)


def evaluate_action_policy(args, project_root, model_label, action_selector):
    """Evaluate a stateless action selector over all YAMLs in one scenario family."""
    paths = scenario_paths(args, project_root)
    selected_env_class = environment_class(args.env)
    episode_rewards = []
    episode_metrics = []

    logger.info(
        "Starting {} evaluation on {} scenario files.".format(
            model_label, len(paths)
        )
    )
    for index, config_path in enumerate(paths):
        env = selected_env_class(load_config(config_path, args))
        env.action_space.seed(args.seed + index)
        rng = np.random.default_rng(args.seed + index)
        obs = unpack_reset(env.reset())
        done = False
        episode_reward = 0.0
        step_infos = []
        step_index = 0

        while not done:
            action = action_selector(env, rng, obs, step_index)
            obs, reward, done, info = unpack_step(env.step(action))
            episode_reward += float(reward)
            step_infos.append(info)
            step_index += 1

        episode_rewards.append(episode_reward)
        episode_metrics.append(episode_metric_means(step_infos))
        if (index + 1) % 10 == 0:
            logger.info("Evaluated {}/{} scenarios.".format(index + 1, len(paths)))

    result_data = {
        "scenario": args.scenario_name,
        "model": model_label,
        "env": args.env,
        "seed": args.seed,
        "num_scenario_files": len(paths),
        "observation_type": args.observation_type,
        "action_mode": args.action_mode,
        "reward_type": args.reward_type,
    }
    result_data.update(aggregate_evaluation(episode_rewards, episode_metrics))

    output_path = result_path(args, project_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result_data, handle, indent=4)

    logger.info(
        "Final {} reward for {}: {:.4f} +/- {:.4f}".format(
            model_label,
            args.scenario_name,
            result_data["mean_reward"],
            result_data["std_reward"],
        )
    )
    logger.info("Results saved to {}".format(output_path))
    return result_data, output_path
