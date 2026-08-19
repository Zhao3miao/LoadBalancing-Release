import argparse
import glob
import json
import os
from pathlib import Path

import yaml
from parl.utils import logger

from common.observation_history import (
    OnlineObservationHistoryBuilder,
    make_observation_history_spec,
)
from common.transformer_sac_agent import TransformerSACAgent
from common.mdp_config import apply_mdp_overrides
from common.offline_evaluation import (
    add_offline_evaluation_args,
    aggregate_evaluation,
    environment_class,
    episode_metric_means,
    load_normalization_stats,
    unpack_reset,
    unpack_step,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate complete-observation Transformer SAC"
    )
    parser.add_argument("--history_length", type=int, default=8)
    return add_offline_evaluation_args(parser, default_results_dir="results")


def main():
    args = build_parser().parse_args()
    env_dir = "{}_scenarios".format(args.env)
    result_root = PROJECT_ROOT / env_dir / args.results_dir
    experiment_dir = result_root / args.scenario_name
    model_scenario = args.model_scenario_name or args.scenario_name
    model_dir = result_root / model_scenario
    model_path = model_dir / "model" / args.model_filename
    if not model_path.exists():
        raise FileNotFoundError("Model not found at {}".format(model_path))
    config_path = model_dir / "history_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            "Transformer history config not found at {}".format(config_path)
        )
    stored = json.loads(config_path.read_text(encoding="utf-8"))
    if int(stored["history_length"]) != args.history_length:
        raise ValueError(
            "Requested history length {} differs from checkpoint {}".format(
                args.history_length, stored["history_length"]
            )
        )

    scenario_dir = PROJECT_ROOT / env_dir / "scenarios" / args.scenario_name
    config_paths = sorted(glob.glob(os.path.join(str(scenario_dir), "*.yaml")))
    if not config_paths:
        raise FileNotFoundError("No scenario files at {}".format(scenario_dir))
    selected_env_class = environment_class(args.env)
    with open(config_paths[0], "r", encoding="utf-8") as handle:
        first_config = apply_mdp_overrides(yaml.safe_load(handle), args)
    dummy_env = selected_env_class(first_config)
    raw_obs_dim = int(dummy_env.observation_space.shape[0])
    action_dim = int(dummy_env.action_space.shape[0])
    if raw_obs_dim != int(stored["raw_obs_dim"]):
        raise ValueError("Evaluation observation dimension differs from checkpoint")
    spec = make_observation_history_spec(raw_obs_dim, args.history_length)
    agent = TransformerSACAgent(
        spec=spec,
        action_dim=action_dim,
        batch_size=256,
        max_size=10000,
        embedding_dim=int(stored["embedding_dim"]),
        num_heads=int(stored["num_heads"]),
        feedforward_dim=int(stored["feedforward_dim"]),
        num_layers=int(stored["num_layers"]),
        hidden_size=int(stored["hidden_size"]),
    )
    agent.restore(str(model_path))
    obs_mean, obs_std = load_normalization_stats(model_dir)

    episode_rewards = []
    episode_metrics = []
    for index, path in enumerate(config_paths):
        with open(path, "r", encoding="utf-8") as handle:
            config = apply_mdp_overrides(yaml.safe_load(handle), args)
        env = selected_env_class(config)
        observation = unpack_reset(env.reset())
        history_builder = OnlineObservationHistoryBuilder(obs_mean, obs_std, spec)
        history_observation = history_builder.reset(observation)
        done = False
        episode_reward = 0.0
        infos = []
        while not done:
            action = agent.predict(history_observation)
            observation, reward, done, info = unpack_step(env.step(action))
            history_observation = history_builder.append(observation)
            episode_reward += reward
            infos.append(info)
        episode_rewards.append(float(episode_reward))
        episode_metrics.append(episode_metric_means(infos))
        if (index + 1) % 10 == 0:
            logger.info("Evaluated {}/{} environments".format(index + 1, len(config_paths)))

    result = {
        "scenario": args.scenario_name,
        "model": "transformer_sac_h{}".format(args.history_length),
        "history_length": args.history_length,
        "history_components": "complete_observation",
        "observation_type": args.observation_type,
        "action_mode": args.action_mode,
        "reward_type": args.reward_type,
    }
    result.update(aggregate_evaluation(episode_rewards, episode_metrics))
    experiment_dir.mkdir(parents=True, exist_ok=True)
    output_path = experiment_dir / args.output_filename
    output_path.write_text(json.dumps(result, indent=4), encoding="utf-8")
    logger.info("Mean reward: {:.6f}".format(result["mean_reward"]))
    logger.info("Saved evaluation to {}".format(output_path))


if __name__ == "__main__":
    main()
