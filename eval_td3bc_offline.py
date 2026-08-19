import argparse
from pathlib import Path

from common.offline_evaluation import (
    add_offline_evaluation_args,
    load_normalization_stats,
    run_offline_evaluation,
)
from common.td3bc_agent import TD3BCAgent


PROJECT_ROOT = Path(__file__).resolve().parent


get_normalization_stats = load_normalization_stats


def create_agent(obs_dim, action_dim):
    return TD3BCAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=256,
        max_size=10000,
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Eval TD3+BC Agent Offline")
    return add_offline_evaluation_args(
        parser,
        default_results_dir="results_td3bc_offline",
    )


def main():
    args = build_parser().parse_args()
    run_offline_evaluation(args, PROJECT_ROOT, "td3bc_offline", create_agent)


if __name__ == "__main__":
    main()
