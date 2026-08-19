import argparse
from pathlib import Path

from common.heuristic_evaluation import (
    add_heuristic_evaluation_args,
    evaluate_action_policy,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def random_action(env, rng, obs, step_index):
    del obs, step_index
    return rng.uniform(
        low=env.action_space.low,
        high=env.action_space.high,
        size=env.action_space.shape,
    ).astype(env.action_space.dtype)


def main():
    parser = argparse.ArgumentParser(description="Evaluate uniformly random actions.")
    args = add_heuristic_evaluation_args(
        parser, default_results_dir="../results/experiments/synthetic/random_action"
    ).parse_args()
    evaluate_action_policy(args, PROJECT_ROOT, "random_action", random_action)


if __name__ == "__main__":
    main()
