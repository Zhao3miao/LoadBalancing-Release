import argparse
from pathlib import Path

from common.cql_agent import CQLAgent
from common.offline_evaluation import add_offline_evaluation_args, run_offline_evaluation


PROJECT_ROOT = Path(__file__).resolve().parent


def create_agent(obs_dim, action_dim):
    return CQLAgent(
        obs_dim=obs_dim,
        action_dim=action_dim,
        batch_size=256,
        max_size=10000,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        entropy_alpha=0.2,
        cql_weight=1.0,
        cql_temperature=1.0,
        cql_num_actions=10,
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Eval CQL Agent Offline")
    return add_offline_evaluation_args(
        parser,
        default_results_dir="results",
        default_scenario_name="test_BS1_right_BS3_left",
    )


def main():
    args = build_parser().parse_args()
    run_offline_evaluation(args, PROJECT_ROOT, "cql_offline", create_agent)


if __name__ == "__main__":
    main()
