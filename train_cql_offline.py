import argparse
import os
import random

import numpy as np
import torch
from parl.utils import logger

from common.cql_agent import CQLAgent
from common.offline_datasets import (
    observation_statistics,
    resolve_offline_datasets,
    write_dataset_manifest,
)
from common.train_offline_utils import (
    load_offline_dataset_bundle_to_agent,
    train_offline,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("Random Seed set to: {}".format(seed))


def build_parser():
    parser = argparse.ArgumentParser(description="Train CQL Agent Offline")
    parser.add_argument("--env", default="synthetic")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument(
        "--train_scenarios",
        nargs="+",
        default=["BS1_right_BS2_right", "BS2_left_BS3_left"],
    )
    parser.add_argument("--test_scenario", required=True)
    parser.add_argument(
        "--ratio", nargs=2, type=float, default=[1.0, 0.0]
    )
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
    parser.add_argument("--entropy_alpha", type=float, default=0.2)
    parser.add_argument("--cql_weight", type=float, default=1.0)
    parser.add_argument("--cql_temperature", type=float, default=1.0)
    parser.add_argument("--cql_num_actions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None)
    parser.add_argument("--data_subdir", default="traj_64")
    parser.add_argument("--offline_data_root", default=None)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be in [0, 1].")
    if args.cql_weight < 0.0:
        parser.error("--cql_weight must be non-negative.")
    if args.cql_temperature <= 0.0:
        parser.error("--cql_temperature must be positive.")
    if args.cql_num_actions <= 0:
        parser.error("--cql_num_actions must be positive.")

    set_seed(args.seed)
    env_dir = args.env + "_scenarios"
    save_path = os.path.join(
        PROJECT_ROOT, env_dir, args.results_dir, args.test_scenario
    )
    bundle = resolve_offline_datasets(
        project_root=PROJECT_ROOT,
        env=args.env,
        train_scenarios=args.train_scenarios,
        test_scenario=args.test_scenario,
        ratios=args.ratio,
        data_seed=args.seed if args.data_seed is None else args.data_seed,
        data_subdir=args.data_subdir,
        offline_data_root=args.offline_data_root,
    )
    for path in bundle.missing_source_paths:
        logger.info("Warning: Source data not found at {}".format(path))
    if not bundle.source.paths:
        logger.info("Error: No valid source data found.")
        return
    missing_required = bundle.missing_required_paths()
    if missing_required:
        for path in missing_required:
            logger.info("Error: Required offline dataset not found at {}".format(path))
        return

    obs_dim, action_dim, obs_mean, obs_std = observation_statistics(bundle)
    logger.info("Detected obs_dim={}, action_dim={}".format(obs_dim, action_dim))
    agent = CQLAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=0.005,
        entropy_alpha=args.entropy_alpha,
        cql_weight=args.cql_weight,
        cql_temperature=args.cql_temperature,
        cql_num_actions=args.cql_num_actions,
    )
    load_offline_dataset_bundle_to_agent(
        agent,
        bundle,
        obs_mean=obs_mean,
        obs_std=obs_std,
        reward_scale=args.reward_scale,
    )
    write_dataset_manifest(
        bundle,
        os.path.join(save_path, "dataset_manifest.json"),
        extra={
            "algorithm": "cql",
            "gamma": args.gamma,
            "reward_scale": args.reward_scale,
            "entropy_alpha": args.entropy_alpha,
            "cql_weight": args.cql_weight,
            "cql_temperature": args.cql_temperature,
            "cql_num_actions": args.cql_num_actions,
            "observation_normalization": (
                "per_link_rsrp_cio_symmetric_association_binary"
            ),
        },
    )
    train_offline(
        agent,
        args.num_steps,
        save_path,
        log_filename="train_cql_result.csv",
        save_interval=args.save_interval,
        save_steps=args.save_steps,
    )
    np.savez(
        os.path.join(save_path, "normalization_params.npz"),
        mean=obs_mean,
        std=obs_std,
    )


if __name__ == "__main__":
    main()
