import argparse
import json
import os
import random

import numpy as np
import torch
from parl.utils import logger

from common.mobility_history import (
    load_mobility_history_dataset_bundle_to_agent,
)
from common.offline_datasets import (
    resolve_offline_datasets,
    user_permutation_invariant_observation_statistics,
    write_dataset_manifest,
)
from common.train_offline_utils import train_offline
from common.structured_sac_agent import (
    REPRESENTATION_VARIANTS,
    StructuredSACAgent,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("Random seed set to {}".format(seed))


def add_model_arguments(parser):
    parser.add_argument(
        "--representation_variant",
        choices=REPRESENTATION_VARIANTS,
        default="full",
        help=(
            "full=fused local/global policy; local_only=user-attention local "
            "policy; global_only=population plus directed-link query policy"
        ),
    )
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--history_len", type=int, default=8)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--feedforward_dim", type=int, default=64)
    return parser


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument(
        "--train_scenarios",
        nargs="+",
        default=["BS1_right_BS2_right", "BS2_left_BS3_left"],
    )
    parser.add_argument("--test_scenario", required=True)
    parser.add_argument("--ratio", nargs=2, type=float, default=[1.0, 0.0])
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
    return add_model_arguments(parser)


def validate_arguments(parser, args):
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be in [0, 1]")
    if args.history_len < 1:
        parser.error("--history_len must be at least 1")
    if args.embedding_dim % args.num_heads != 0:
        parser.error("--embedding_dim must be divisible by --num_heads")


def model_kwargs(args):
    return {
        "hidden_size": args.hidden_size,
        "history_len": args.history_len,
        "embedding_dim": args.embedding_dim,
        "num_heads": args.num_heads,
        "feedforward_dim": args.feedforward_dim,
        "representation_variant": args.representation_variant,
        "use_auxiliary_loss": False,
    }


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(parser, args)
    set_seed(args.seed)

    save_path = os.path.join(
        PROJECT_ROOT,
        args.env + "_scenarios",
        args.results_dir,
        args.test_scenario,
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
        logger.info("Warning: source data not found at {}".format(path))
    if not bundle.source.paths:
        raise FileNotFoundError("No valid source data found")
    missing_required = bundle.missing_required_paths()
    if missing_required:
        raise FileNotFoundError(
            "Required offline dataset not found: {}".format(
                ", ".join(missing_required)
            )
        )

    base_obs_dim, action_dim, obs_mean, obs_std = (
        user_permutation_invariant_observation_statistics(bundle)
    )
    kwargs = model_kwargs(args)
    agent = StructuredSACAgent(
        base_obs_dim=base_obs_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=0.005,
        alpha=0.2,
        **kwargs,
    )
    load_mobility_history_dataset_bundle_to_agent(
        agent,
        bundle,
        obs_mean=obs_mean,
        obs_std=obs_std,
        reward_scale=args.reward_scale,
        history_len=args.history_len,
    )

    os.makedirs(save_path, exist_ok=True)
    architecture = {
        "method": "structured_sac",
        "base_obs_dim": base_obs_dim,
        "augmented_obs_dim": agent.obs_dim,
        **kwargs,
    }
    write_dataset_manifest(
        bundle,
        os.path.join(save_path, "dataset_manifest.json"),
        extra={
            "algorithm": "structured_sac",
            "gamma": args.gamma,
            "reward_scale": args.reward_scale,
            "observation_normalization": "bs_shared_rsrp_user_invariant",
            "architecture": architecture,
        },
    )
    with open(
        os.path.join(save_path, "model_config.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(architecture, handle, indent=2, sort_keys=True)

    train_offline(
        agent,
        args.num_steps,
        save_path,
        save_interval=args.save_interval,
        save_steps=args.save_steps,
    )
    np.savez(
        os.path.join(save_path, "normalization_params.npz"),
        mean=obs_mean,
        std=obs_std,
    )
    logger.info("Saved outputs to {}".format(save_path))


if __name__ == "__main__":
    main()
