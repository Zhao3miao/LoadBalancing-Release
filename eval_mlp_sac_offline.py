import argparse
from pathlib import Path

from common.offline_evaluation import (
    add_offline_evaluation_args,
    load_normalization_stats,
    run_offline_evaluation,
)
from common.mlp_sac_agent import MLPSACAgent


PROJECT_ROOT = Path(__file__).resolve().parent


get_normalization_stats = load_normalization_stats


def create_agent(obs_dim, action_dim):
    return MLPSACAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=256,
        max_size=10000,
        lr=0.0003,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Eval SAC Agent Offline")
    return add_offline_evaluation_args(
        parser,
        default_results_dir="results",
        default_scenario_name="test_BS1_right_BS3_left",
    )


def main():
    args = build_parser().parse_args()
    run_offline_evaluation(args, PROJECT_ROOT, "mlp_sac_offline", create_agent)


if __name__ == "__main__":
    main()
