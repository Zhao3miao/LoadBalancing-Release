import glob
import json
import os
from pathlib import Path

import numpy as np
import yaml
from parl.utils import logger

from common.mdp_config import add_mdp_override_args, apply_mdp_overrides
from common.train_offline_utils import normalize_obs


METRICS = {
    "throughput": "throughput",
    "load_balance": "load_balance",
    "handover": "handover_count",
    "pingpong": "pingpong_count",
    "cio_change": "cio_change",
}


def add_offline_evaluation_args(
    parser,
    default_results_dir,
    default_scenario_name=None,
):
    """Add the common CLI contract without removing historical arguments."""
    parser.add_argument("--env", default="synthetic", help="Environment to use.")
    parser.add_argument(
        "--results_dir",
        default=default_results_dir,
        help="Directory where results are saved.",
    )
    if default_scenario_name is None:
        parser.add_argument("--scenario_name", type=str, required=True)
    else:
        parser.add_argument(
            "--scenario_name",
            type=str,
            default=default_scenario_name,
            help="Name of the scenario folder to evaluate on.",
        )
    parser.add_argument(
        "--model_scenario_name",
        type=str,
        default=None,
        help=(
            "Optional scenario folder from which to load the model and "
            "normalization statistics. Defaults to --scenario_name."
        ),
    )
    parser.add_argument(
        "--model_filename",
        type=str,
        default="model_step_20000.ckpt",
        help="Filename to load from the experiment's model directory.",
    )
    parser.add_argument(
        "--output_filename",
        type=str,
        default="evaluation_step_20000.json",
        help="Filename for the evaluation JSON in the evaluated scenario directory.",
    )
    add_mdp_override_args(parser)
    return parser


def load_normalization_stats(experiment_dir):
    """Load both current and historical normalization key formats."""
    params_path = Path(experiment_dir) / "normalization_params.npz"
    if not params_path.exists():
        raise FileNotFoundError(
            "Normalization params not found at {}".format(params_path)
        )
    logger.info("Loading normalization stats from {}...".format(params_path))
    with np.load(str(params_path), allow_pickle=False) as data:
        if "mean" in data.files and "std" in data.files:
            return np.asarray(data["mean"]), np.asarray(data["std"])
        if "obs_mean" in data.files and "obs_std" in data.files:
            return np.asarray(data["obs_mean"]), np.asarray(data["obs_std"])
    raise ValueError(
        "Normalization file {} has neither mean/std nor obs_mean/obs_std".format(
            params_path
        )
    )


def environment_class(env_name):
    if env_name == "synthetic":
        from env.cio_load_balancing_env import CIOLoadBalancingEnv
    elif env_name == "real":
        from env.cio_load_balancing_env_real import CIOLoadBalancingEnv
    else:
        raise ValueError("Unsupported environment: {}".format(env_name))
    return CIOLoadBalancingEnv


def unpack_reset(reset_result):
    """Support both Gym and Gymnasium reset contracts."""
    if isinstance(reset_result, tuple):
        return reset_result[0]
    return reset_result


def unpack_step(step_result):
    """Return next_obs, reward, done and info for 4- or 5-item steps."""
    if len(step_result) == 5:
        next_obs, reward, terminated, truncated, info = step_result
        return next_obs, reward, bool(terminated or truncated), info
    if len(step_result) == 4:
        next_obs, reward, done, info = step_result
        return next_obs, reward, bool(done), info
    raise ValueError(
        "Environment step must return 4 or 5 values, got {}".format(
            len(step_result)
        )
    )


def episode_metric_means(step_infos):
    """Match the historical per-episode mean aggregation exactly."""
    result = {}
    for output_name, info_key in METRICS.items():
        values = [info.get(info_key, 0) for info in step_infos]
        result[output_name] = float(np.mean(values)) if values else 0.0
    return result


def aggregate_evaluation(episode_rewards, episode_metrics):
    """Aggregate episode rewards and metric means into the legacy JSON fields."""
    result = {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
    }
    for metric_name in METRICS:
        values = [metrics[metric_name] for metrics in episode_metrics]
        result["mean_{}".format(metric_name)] = float(np.mean(values))
        result["std_{}".format(metric_name)] = float(np.std(values))
    return result


def evaluate_offline_policy(
    args,
    project_root,
    model_label,
    agent_factory,
    env_class=None,
    observation_adapter_factory=None,
    agent_post_restore=None,
):
    """Evaluate one offline policy and write a summary JSON."""
    project_root = Path(project_root)
    env_dir = "{}_scenarios".format(args.env)
    result_root = project_root / env_dir / args.results_dir
    experiment_dir = result_root / args.scenario_name
    model_scenario_name = args.model_scenario_name or args.scenario_name
    model_experiment_dir = result_root / model_scenario_name
    model_path = model_experiment_dir / "model" / args.model_filename

    if not model_path.exists():
        raise FileNotFoundError("Model not found at {}".format(model_path))
    logger.info("Found model at: {}".format(model_path))
    obs_mean, obs_std = load_normalization_stats(model_experiment_dir)

    scenario_dir = project_root / env_dir / "scenarios" / args.scenario_name
    if not scenario_dir.exists():
        raise FileNotFoundError(
            "Scenario directory not found at {}".format(scenario_dir)
        )
    config_paths = sorted(glob.glob(os.path.join(str(scenario_dir), "*.yaml")))
    if not config_paths:
        raise FileNotFoundError("No .yaml files found in {}".format(scenario_dir))
    logger.info("Found {} scenario files.".format(len(config_paths)))

    selected_env_class = env_class or environment_class(args.env)
    with open(config_paths[0], "r", encoding="utf-8") as handle:
        first_config = apply_mdp_overrides(yaml.safe_load(handle), args)
    dummy_env = selected_env_class(first_config)
    obs_dim = int(dummy_env.observation_space.shape[0])
    action_dim = int(dummy_env.action_space.shape[0])
    agent = agent_factory(obs_dim, action_dim)
    agent.restore(str(model_path))
    if agent_post_restore is not None:
        agent_post_restore(agent)
    logger.info("Model loaded successfully.")

    episode_rewards = []
    episode_metrics = []
    for index, config_path in enumerate(config_paths):
        with open(config_path, "r", encoding="utf-8") as handle:
            config = apply_mdp_overrides(yaml.safe_load(handle), args)
        env = selected_env_class(config)
        obs = unpack_reset(env.reset())
        observation_adapter = None
        if observation_adapter_factory is not None:
            observation_adapter = observation_adapter_factory(
                obs_mean=obs_mean,
                obs_std=obs_std,
                obs_dim=obs_dim,
                action_dim=action_dim,
            )
            observation_adapter.reset()
        done = False
        episode_reward = 0.0
        step_infos = []

        while not done:
            if observation_adapter is None:
                normalized_obs = normalize_obs(
                    obs, mean=obs_mean, std=obs_std
                )
            else:
                normalized_obs = observation_adapter.transform(obs)
            action = agent.predict(normalized_obs)
            obs, reward, done, info = unpack_step(env.step(action))
            episode_reward += reward
            step_infos.append(info)

        episode_rewards.append(float(episode_reward))
        episode_metrics.append(episode_metric_means(step_infos))
        if (index + 1) % 10 == 0:
            logger.info(
                "Evaluated {}/{} scenarios.".format(index + 1, len(config_paths))
            )

    result_data = {
        "scenario": args.scenario_name,
        "model": model_label,
    }
    result_data.update(aggregate_evaluation(episode_rewards, episode_metrics))
    result_data.update(
        {
            "observation_type": args.observation_type,
            "action_mode": args.action_mode,
            "reward_type": args.reward_type,
        }
    )

    logger.info("Final {} Evaluation for {}:".format(model_label, args.scenario_name))
    logger.info("Mean Reward: {:.4f}".format(result_data["mean_reward"]))
    logger.info("Mean Throughput: {:.4f}".format(result_data["mean_throughput"]))
    logger.info("Mean Load Balance: {:.4f}".format(result_data["mean_load_balance"]))
    logger.info("Mean Handover: {:.4f}".format(result_data["mean_handover"]))
    logger.info("Mean Pingpong: {:.4f}".format(result_data["mean_pingpong"]))
    logger.info("Mean CIO Change: {:.4f}".format(result_data["mean_cio_change"]))

    experiment_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiment_dir / args.output_filename
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result_data, handle, indent=4)
    logger.info("Results saved to {}".format(output_path))
    return result_data, output_path


def run_offline_evaluation(
    args,
    project_root,
    model_label,
    agent_factory,
    observation_adapter_factory=None,
    agent_post_restore=None,
):
    """CLI boundary with concise errors matching the old entrypoints."""
    try:
        return evaluate_offline_policy(
            args=args,
            project_root=project_root,
            model_label=model_label,
            agent_factory=agent_factory,
            observation_adapter_factory=observation_adapter_factory,
            agent_post_restore=agent_post_restore,
        )
    except (FileNotFoundError, ValueError) as error:
        logger.info("Error: {}".format(error))
        raise SystemExit(1)
