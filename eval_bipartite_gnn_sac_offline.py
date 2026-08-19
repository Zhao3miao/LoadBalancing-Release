import argparse
import json
from pathlib import Path

from common.bipartite_gnn_sac_agent import BipartiteGNNSACAgent
from common.offline_evaluation import (
    add_offline_evaluation_args,
    run_offline_evaluation,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    return add_offline_evaluation_args(
        parser,
        default_results_dir="results",
        default_scenario_name="BS1_right_BS2_loiter_BS3_left",
    )


def main():
    args = build_parser().parse_args()
    model_scenario = args.model_scenario_name or args.scenario_name
    config_path = (
        PROJECT_ROOT
        / "{}_scenarios".format(args.env)
        / args.results_dir
        / model_scenario
        / "bipartite_gnn_config.json"
    )
    if not config_path.exists():
        raise FileNotFoundError(
            "Bipartite-GNN config not found at {}".format(config_path)
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    def create_agent(obs_dim, action_dim):
        if obs_dim != int(config["obs_dim"]):
            raise ValueError("Evaluation observation dimension differs from checkpoint")
        if action_dim != int(config["action_dim"]):
            raise ValueError("Evaluation action dimension differs from checkpoint")
        return BipartiteGNNSACAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            batch_size=256,
            max_size=10000,
            lr=0.0001,
            gamma=0.99,
            tau=0.005,
            alpha=0.2,
            hidden_size=int(config["hidden_size"]),
            embedding_dim=int(config["embedding_dim"]),
            num_layers=int(config.get("num_layers", 2)),
        )

    run_offline_evaluation(
        args,
        PROJECT_ROOT,
        "bipartite_gnn_sac_offline",
        create_agent,
    )


if __name__ == "__main__":
    main()
