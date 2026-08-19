import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from parl.utils import logger

from common.bipartite_gnn_sac_agent import BipartiteGNNSACAgent
from common.offline_datasets import (
    resolve_offline_datasets,
    user_permutation_invariant_observation_statistics,
    write_dataset_manifest,
)
from common.train_offline_utils import (
    load_offline_dataset_bundle_to_agent,
    train_offline,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("Random seed set to {}".format(seed))


def add_model_arguments(parser):
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=2)
    return parser


def model_kwargs(args):
    return {
        "hidden_size": args.hidden_size,
        "embedding_dim": args.embedding_dim,
        "num_layers": args.num_layers,
    }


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
    if args.embedding_dim < 1:
        parser.error("--embedding_dim must be positive")
    if args.num_layers < 1:
        parser.error("--num_layers must be positive")


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(parser, args)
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
    for path in bundle.missing_source_paths:
        logger.info("Warning: source data not found at {}".format(path))
    if not bundle.source.paths:
        raise FileNotFoundError("No valid source data found")
    missing = bundle.missing_required_paths()
    if missing:
        raise FileNotFoundError(
            "Required offline dataset not found: {}".format(", ".join(missing))
        )

    obs_dim, action_dim, obs_mean, obs_std = (
        user_permutation_invariant_observation_statistics(bundle)
    )
    kwargs = model_kwargs(args)
    agent = BipartiteGNNSACAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=args.batch_size,
        max_size=args.max_buffer_size,
        lr=args.lr,
        gamma=args.gamma,
        tau=0.005,
        alpha=0.2,
        **kwargs,
    )
    load_offline_dataset_bundle_to_agent(
        agent,
        bundle,
        obs_mean=obs_mean,
        obs_std=obs_std,
        reward_scale=args.reward_scale,
    )

    save_path = (
        PROJECT_ROOT
        / "{}_scenarios".format(args.env)
        / args.results_dir
        / args.test_scenario
    )
    save_path.mkdir(parents=True, exist_ok=True)
    config = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        **kwargs,
    }
    (save_path / "bipartite_gnn_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    write_dataset_manifest(
        bundle,
        save_path / "dataset_manifest.json",
        extra={
            "algorithm": "bipartite_gnn_sac",
            "graph": "edge_aware_graphsage",
            "edge_features": ["rsrp", "association"],
            "link_features": ["cio"],
            "history_length": 1,
            "message_passing_steps": args.num_layers,
            "auxiliary_loss": False,
            "gamma": args.gamma,
            "reward_scale": args.reward_scale,
            "observation_normalization": (
                "bs_shared_rsrp_cio_symmetric_association_binary"
            ),
            **config,
        },
    )
    train_offline(
        agent,
        args.num_steps,
        str(save_path),
        log_filename="train_bipartite_gnn_sac_result.csv",
        save_interval=args.save_interval,
        save_steps=args.save_steps,
    )
    np.savez(
        save_path / "normalization_params.npz",
        mean=obs_mean,
        std=obs_std,
    )


if __name__ == "__main__":
    main()
