import os
import sys
import numpy as np
import argparse
import random
import torch
from parl.utils import logger
from common.mlp_sac_agent import MLPSACAgent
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
DEFAULT_RESULTS_DIR = "results1"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random Seed set to: {seed}")


def main():
    parser = argparse.ArgumentParser(description="Train SAC Agent Offline")
    parser.add_argument(
        "--env", default="synthetic", help="Environment to use."
    )
    parser.add_argument(
        "--results_dir",
        default=DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--train_scenarios",
        nargs="+",
        default=["BS1_right_BS2_right", "BS2_left_BS3_left"],
        help="Name of the train scenarios",
    )
    parser.add_argument(
        "--test_scenario",
        required=True,
        help="Name of the test scenario",
    )
    parser.add_argument(
        "--ratio",
        nargs=2,
        type=float,
        default=[1.0, 0.0],
        help="Replay ratios in source target order.",
    )
    parser.add_argument(
        "--num_steps", type=int, default=20000, help="Offline training steps"
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=1000,
        help="Save model checkpoint every N training steps. Set <= 0 to disable.",
    )
    parser.add_argument(
        "--save_steps",
        nargs="+",
        type=int,
        default=[5000, 10000, 15000, 20000],
        help="Optional exact checkpoint steps; overrides --save_interval.",
    )
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument(
        "--max_buffer_size", type=int, default=300000, help="Replay buffer size"
    )
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor used by SAC critic targets.",
    )
    parser.add_argument(
        "--reward_scale",
        type=float,
        default=10.0,
        help="Multiplier applied to offline rewards when loading data.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--data_seed",
        type=int,
        default=None,
        help="Seed-specific offline_data subdirectory to read, e.g. seed_42.",
    )
    parser.add_argument(
        "--data_subdir",
        type=str,
        default="traj_64",
        help="Optional subdirectory under seed_<data_seed>, e.g. traj_16.",
    )
    parser.add_argument(
        "--offline_data_root",
        type=str,
        default=None,
        help=(
            "Optional offline data root containing <scenario>/seed_<seed>/...; "
            "defaults to <env>_scenarios/offline_data."
        ),
    )
    args = parser.parse_args()

    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be in [0, 1].")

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

    logger.info(f"Training Configuration:")
    obs_dim, action_dim, obs_mean, obs_std = observation_statistics(bundle)
    logger.info(f"Detected obs_dim={obs_dim}, action_dim={action_dim}")
    logger.info(
        f"Normalization params: mean_shape={obs_mean.shape}, std_shape={obs_std.shape}"
    )

    agent = MLPSACAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=0.005,
        alpha=0.2,
    )

    load_offline_dataset_bundle_to_agent(
        agent,
        bundle,
        obs_mean=obs_mean,
        obs_std=obs_std,
        reward_scale=args.reward_scale,
    )

    logger.info(f"- Output Dir: {save_path}")
    write_dataset_manifest(
        bundle,
        os.path.join(save_path, "dataset_manifest.json"),
        extra={
            "algorithm": "mlp_sac",
            "gamma": args.gamma,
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
        save_interval=args.save_interval,
        save_steps=args.save_steps,
    )

    norm_save_path = os.path.join(save_path, "normalization_params.npz")
    np.savez(norm_save_path, mean=obs_mean, std=obs_std)
    logger.info(f"Saved normalization params to {norm_save_path}")


if __name__ == "__main__":
    main()
