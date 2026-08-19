import argparse
import os
import random
import sys

import numpy as np
import torch
from parl.utils import logger

from common.td3bc_agent import TD3BCAgent
from common.offline_datasets import (
    observation_statistics,
    resolve_offline_datasets,
    write_dataset_manifest,
)
from common.train_offline_utils import (
    load_offline_dataset_bundle_to_agent,
    train_offline,
)


sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RESULTS_DIR = "results_td3bc_offline"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random Seed set to: {seed}")


def main():
    parser = argparse.ArgumentParser(description="Train TD3+BC Agent Offline")
    parser.add_argument("--env", default="synthetic", help="Environment to use.")
    parser.add_argument("--results_dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--train_scenarios",
        nargs="+",
        default=["BS1_right_BS2_right", "BS2_left_BS3_left"],
        help="Name of the train scenarios",
    )
    parser.add_argument("--test_scenario", required=True)
    parser.add_argument(
        "--ratio",
        nargs=2,
        type=float,
        default=[1.0, 0.0],
        help="Replay ratios in source target order.",
    )
    parser.add_argument("--num_steps", type=int, default=20000)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument(
        "--save_steps",
        nargs="+",
        type=int,
        default=[5000, 10000, 15000, 20000],
        help="Optional exact checkpoint steps; overrides --save_interval.",
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_buffer_size", type=int, default=300000)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--reward_scale", type=float, default=10.0)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--alpha", type=float, default=2.5)
    parser.add_argument("--policy_noise", type=float, default=0.2)
    parser.add_argument("--noise_clip", type=float, default=0.5)
    parser.add_argument("--policy_freq", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None)
    parser.add_argument("--data_subdir", type=str, default="traj_64")
    parser.add_argument("--offline_data_root", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    env_dir = args.env + "_scenarios"
    save_path = os.path.join(CURRENT_DIR, env_dir, args.results_dir, args.test_scenario)
    bundle = resolve_offline_datasets(
        project_root=CURRENT_DIR,
        env=args.env,
        train_scenarios=args.train_scenarios,
        test_scenario=args.test_scenario,
        ratios=args.ratio,
        data_seed=args.seed if args.data_seed is None else args.data_seed,
        data_subdir=args.data_subdir,
        offline_data_root=args.offline_data_root,
    )
    for path in bundle.missing_source_paths:
        logger.info(f"Warning: Source data not found at {path}")
    if not bundle.source.paths:
        logger.info("Error: No valid source data found.")
        return
    missing_required = bundle.missing_required_paths()
    if missing_required:
        for path in missing_required:
            logger.info(f"Error: Required offline dataset not found at {path}")
        return

    obs_dim, action_dim, obs_mean, obs_std = observation_statistics(bundle)
    logger.info(f"Detected obs_dim={obs_dim}, action_dim={action_dim}")
    logger.info(
        f"Normalization params: mean_shape={obs_mean.shape}, std_shape={obs_std.shape}"
    )

    agent = TD3BCAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=args.tau,
        alpha=args.alpha,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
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
            "algorithm": "td3bc",
            "reward_scale": args.reward_scale,
            "observation_normalization": (
                "per_link_rsrp_cio_symmetric_association_binary"
            ),
        },
    )

    train_offline(
        agent,
        args.num_steps,
        save_path,
        log_filename="train_td3bc_result.csv",
        save_interval=args.save_interval,
        save_steps=args.save_steps,
    )
    np.savez(os.path.join(save_path, "normalization_params.npz"), mean=obs_mean, std=obs_std)


if __name__ == "__main__":
    main()
