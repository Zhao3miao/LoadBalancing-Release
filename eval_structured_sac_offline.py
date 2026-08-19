import argparse
from pathlib import Path

from common.mobility_history import MobilityHistoryObservationAdapter
from common.offline_evaluation import (
    add_offline_evaluation_args,
    run_offline_evaluation,
)
from common.structured_sac_agent import (
    StructuredSACAgent,
)
from train_structured_sac_offline import add_model_arguments, model_kwargs


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = add_model_arguments(
        argparse.ArgumentParser(description=__doc__)
    )
    return add_offline_evaluation_args(
        parser,
        default_results_dir="results",
        default_scenario_name="BS1_right_BS2_loiter_BS3_left",
    )


def main():
    args = build_parser().parse_args()

    def create_agent(obs_dim, action_dim):
        return StructuredSACAgent(
            base_obs_dim=obs_dim,
            action_dim=action_dim,
            batch_size=256,
            max_size=10000,
            lr=0.0001,
            gamma=0.99,
            tau=0.005,
            alpha=0.2,
            **model_kwargs(args),
        )

    def create_observation_adapter(obs_mean, obs_std, obs_dim, action_dim):
        return MobilityHistoryObservationAdapter(
            obs_mean=obs_mean,
            obs_std=obs_std,
            base_obs_dim=obs_dim,
            action_dim=action_dim,
            history_len=args.history_len,
        )

    run_offline_evaluation(
        args,
        PROJECT_ROOT,
        "structured_sac_offline",
        create_agent,
        observation_adapter_factory=create_observation_adapter,
    )


if __name__ == "__main__":
    main()
