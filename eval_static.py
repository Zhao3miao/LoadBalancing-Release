import argparse
from pathlib import Path

import numpy as np

from common.heuristic_evaluation import (
    add_heuristic_evaluation_args,
    evaluate_action_policy,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def fixed_cio_action(env, rng, obs, step_index):
    del rng, obs, step_index
    return np.zeros(env.action_space.shape, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a fixed zero-CIO policy."
    )
    args = add_heuristic_evaluation_args(
        parser, default_results_dir="../results/experiments/synthetic/fixed_cio"
    ).parse_args()
    evaluate_action_policy(args, PROJECT_ROOT, "fixed_cio", fixed_cio_action)


if __name__ == "__main__":
    main()
