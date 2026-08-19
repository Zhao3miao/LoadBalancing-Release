import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from parl.utils import logger

from common.observation_history import (
    build_observation_history_transitions,
    make_observation_history_spec,
)
from common.transformer_sac_agent import TransformerSACAgent
from common.offline_datasets import (
    observation_statistics,
    resolve_offline_datasets,
    write_dataset_manifest,
)
from common.train_offline_utils import (
    normalize_reward,
    stratified_ratio_indices,
    train_offline,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_observation_history_bundle(
    agent, bundle, mean, std, spec, reward_scale
):
    total = 0
    for role in bundle.roles():
        if not role.enabled:
            continue
        for path in role.paths:
            logger.info("Loading complete observation history from {}".format(path))
            with np.load(path, allow_pickle=False) as data:
                observation, next_observation = build_observation_history_transitions(
                    data,
                    mean,
                    std,
                    spec,
                )
                indices = stratified_ratio_indices(
                    data, role.ratio, stratify_key=role.stratify_key
                )
                actions = np.asarray(data["action"])
                rewards = normalize_reward(
                    np.asarray(data["reward"]), reward_scale=reward_scale
                )
                terminals = np.asarray(data["terminal"])
                for index in indices:
                    agent.append(
                        observation[index],
                        actions[index],
                        rewards[index],
                        next_observation[index],
                        terminals[index],
                    )
                total += len(indices)
                logger.info(
                    "Loaded {}/{} transitions for role {}".format(
                        len(indices), len(observation), role.name
                    )
                )
    logger.info("Loaded {} observation-history transitions in total".format(total))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train complete-observation Transformer SAC Offline"
    )
    parser.add_argument("--env", default="synthetic")
    parser.add_argument("--results_dir", default="results1")
    parser.add_argument(
        "--train_scenarios",
        nargs="+",
        default=["BS1_right_BS2_right", "BS2_left_BS3_left"],
    )
    parser.add_argument("--test_scenario", required=True)
    parser.add_argument("--ratio", nargs=2, type=float, default=[1.0, 0.0])
    parser.add_argument("--history_length", type=int, default=8)
    parser.add_argument("--num_steps", type=int, default=20000)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument(
        "--save_steps",
        nargs="+",
        type=int,
        default=[5000, 10000, 15000, 20000],
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_buffer_size", type=int, default=300000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--reward_scale", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None)
    parser.add_argument("--data_subdir", type=str, default="traj_64")
    parser.add_argument("--offline_data_root", type=str, default=None)
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--feedforward_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--hidden_size", type=int, default=256)
    return parser


def main():
    args = build_parser().parse_args()
    set_seed(args.seed)
    bundle = resolve_offline_datasets(
        project_root=str(PROJECT_ROOT),
        env=args.env,
        train_scenarios=args.train_scenarios,
        test_scenario=args.test_scenario,
        ratios=args.ratio,
        data_seed=args.seed if args.data_seed is None else args.data_seed,
        data_subdir=args.data_subdir,
        offline_data_root=args.offline_data_root,
    )
    missing = bundle.missing_required_paths()
    if missing:
        raise FileNotFoundError("Missing required datasets: {}".format(missing))

    raw_obs_dim, action_dim, obs_mean, obs_std = observation_statistics(bundle)
    spec = make_observation_history_spec(raw_obs_dim, args.history_length)
    agent = TransformerSACAgent(
        spec=spec,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        hidden_size=args.hidden_size,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        feedforward_dim=args.feedforward_dim,
        num_layers=args.num_layers,
    )
    load_observation_history_bundle(
        agent, bundle, obs_mean, obs_std, spec, reward_scale=args.reward_scale
    )

    env_dir = args.env + "_scenarios"
    save_path = PROJECT_ROOT / env_dir / args.results_dir / args.test_scenario
    save_path.mkdir(parents=True, exist_ok=True)
    write_dataset_manifest(
        bundle,
        save_path / "dataset_manifest.json",
        extra={
            "algorithm": "transformer_sac",
            "history_length": args.history_length,
            "history_components": "complete_observation",
            "padding": "zero_after_normalization_with_attention_mask",
            "history_observation_dim": spec.history_obs_dim,
            "normalization": (
                "per_link_rsrp_cio_symmetric_association_binary"
            ),
            "gamma": args.gamma,
            "reward_scale": args.reward_scale,
        },
    )
    (save_path / "history_config.json").write_text(
        json.dumps(
            {
                "history_length": args.history_length,
                "raw_obs_dim": raw_obs_dim,
                "history_obs_dim": spec.history_obs_dim,
                "action_dim": action_dim,
                "embedding_dim": args.embedding_dim,
                "num_heads": args.num_heads,
                "feedforward_dim": args.feedforward_dim,
                "num_layers": args.num_layers,
                "hidden_size": args.hidden_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    train_offline(
        agent,
        args.num_steps,
        str(save_path),
        save_interval=args.save_interval,
        save_steps=args.save_steps,
        log_filename="train_transformer_sac_result.csv",
    )
    np.savez(save_path / "normalization_params.npz", mean=obs_mean, std=obs_std)


if __name__ == "__main__":
    main()
