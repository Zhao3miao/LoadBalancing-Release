import argparse
import json
from pathlib import Path

import numpy as np
from parl.utils import logger

from common.heuristic_evaluation import (
    add_heuristic_evaluation_args,
    load_config,
    result_path,
    scenario_paths,
)
from common.offline_evaluation import (
    aggregate_evaluation,
    environment_class,
    episode_metric_means,
    unpack_reset,
    unpack_step,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def _snapshot_optional(mapping, key):
    return (key in mapping, mapping.get(key))


def _restore_optional(mapping, key, state):
    existed, value = state
    if existed:
        mapping[key] = value
    else:
        mapping.pop(key, None)


def snapshot_env_response_state(env):
    """Capture every field mutated by candidate-response evaluation."""
    return {
        "cio_matrix": dict(env.cio_matrix),
        "last_handover_count": env.last_handover_count,
        "last_pingpong_count": env.last_pingpong_count,
        "last_handover_baseline": getattr(env, "last_handover_baseline", 0),
        "last_pingpong_baseline": getattr(env, "last_pingpong_baseline", 0),
        "last_cio_change_magnitude": env.last_cio_change_magnitude,
        "devices": [
            {
                "connected_bs_id": (
                    device["connected_bs"]["id"]
                    if device.get("connected_bs") is not None
                    else None
                ),
                "previous_connected_bs_id": device.get("previous_connected_bs_id"),
                "recent_handover": device.get("recent_handover", 0.0),
                "required_prbs": _snapshot_optional(device, "required_prbs"),
                "rate_per_prb": _snapshot_optional(device, "rate_per_prb"),
                "achieved_rate": _snapshot_optional(device, "achieved_rate"),
            }
            for device in env.mobile_devices
        ],
        "base_stations": [
            {
                "connected_device_ids": [
                    device["id"] for device in bs.get("connected_devices", [])
                ],
                "load": bs.get("load", 0.0),
                "throughput": bs.get("throughput", 0.0),
                "resource_utilization": bs.get("resource_utilization", 0.0),
                "offered_load": bs.get("offered_load", 0.0),
                "served_utilization": bs.get("served_utilization", 0.0),
                "required_prbs": bs.get("required_prbs", 0),
                "mcs_distribution": list(bs.get("mcs_distribution", [])),
            }
            for bs in env.base_stations
        ],
    }


def restore_env_response_state(env, snapshot):
    bs_by_id = {bs["id"]: bs for bs in env.base_stations}
    device_by_id = {device["id"]: device for device in env.mobile_devices}

    env.cio_matrix = dict(snapshot["cio_matrix"])
    env.last_handover_count = snapshot["last_handover_count"]
    env.last_pingpong_count = snapshot["last_pingpong_count"]
    env.last_handover_baseline = snapshot["last_handover_baseline"]
    env.last_pingpong_baseline = snapshot["last_pingpong_baseline"]
    env.last_cio_change_magnitude = snapshot["last_cio_change_magnitude"]

    for bs, state in zip(env.base_stations, snapshot["base_stations"]):
        bs["connected_devices"] = [
            device_by_id[device_id] for device_id in state["connected_device_ids"]
        ]
        for key in (
            "load",
            "throughput",
            "resource_utilization",
            "offered_load",
            "served_utilization",
            "required_prbs",
        ):
            bs[key] = state[key]
        bs["mcs_distribution"] = list(state["mcs_distribution"])

    for device, state in zip(env.mobile_devices, snapshot["devices"]):
        bs_id = state["connected_bs_id"]
        device["connected_bs"] = bs_by_id[bs_id] if bs_id is not None else None
        device["previous_connected_bs_id"] = state["previous_connected_bs_id"]
        device["recent_handover"] = state["recent_handover"]
        _restore_optional(device, "required_prbs", state["required_prbs"])
        _restore_optional(device, "rate_per_prb", state["rate_per_prb"])
        _restore_optional(device, "achieved_rate", state["achieved_rate"])


def evaluate_current_response(env, action):
    """Score an action on currently observed radio conditions without advancing time."""
    snapshot = snapshot_env_response_state(env)
    baseline_cio_matrix = dict(env.cio_matrix)
    try:
        env._apply_cio_action(action)
        env.last_handover_baseline, env.last_pingpong_baseline = (
            env._get_hypothetical_connections(baseline_cio_matrix)
        )
        env._update_connections()
        env._calculate_load()
        throughput = env._calculate_throughput()
        fairness = env._calculate_fairness()
        blocking = env._calculate_blocking()
        reward = env._calculate_reward(throughput, fairness, blocking)
        return float(reward)
    finally:
        restore_env_response_state(env, snapshot)


def choose_greedy_action(env, rng, num_candidates, include_zero):
    actions = []
    if include_zero:
        actions.append(np.zeros(env.action_space.shape, dtype=np.float32))
    for _ in range(num_candidates):
        actions.append(
            rng.uniform(
                low=env.action_space.low,
                high=env.action_space.high,
                size=env.action_space.shape,
            ).astype(env.action_space.dtype)
        )

    rewards = np.asarray(
        [evaluate_current_response(env, action) for action in actions],
        dtype=np.float64,
    )
    return actions[int(np.argmax(rewards))]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate one-step greedy CIO control by random shooting."
    )
    add_heuristic_evaluation_args(
        parser, default_results_dir="../results/experiments/synthetic/greedy"
    )
    parser.add_argument(
        "--num_candidates",
        type=int,
        default=128,
        help="Number of random candidate actions evaluated at each decision step.",
    )
    parser.add_argument(
        "--no_zero_candidate",
        action="store_true",
        help="Exclude the zero-increment action from the candidate set.",
    )
    args = parser.parse_args()
    if args.num_candidates <= 0:
        parser.error("--num_candidates must be positive")

    paths = scenario_paths(args, PROJECT_ROOT)
    selected_env_class = environment_class(args.env)
    episode_rewards = []
    episode_metrics = []

    logger.info(
        "Starting greedy evaluation on {} scenario files with {} random candidates plus zero={}.".format(
            len(paths), args.num_candidates, not args.no_zero_candidate
        )
    )
    for index, config_path in enumerate(paths):
        env = selected_env_class(load_config(config_path, args))
        rng = np.random.default_rng(args.seed + index)
        obs = unpack_reset(env.reset())
        done = False
        episode_reward = 0.0
        step_infos = []

        while not done:
            action = choose_greedy_action(
                env,
                rng,
                num_candidates=args.num_candidates,
                include_zero=not args.no_zero_candidate,
            )
            obs, reward, done, info = unpack_step(env.step(action))
            episode_reward += float(reward)
            step_infos.append(info)

        episode_rewards.append(episode_reward)
        episode_metrics.append(episode_metric_means(step_infos))
        if (index + 1) % 10 == 0:
            logger.info("Evaluated {}/{} scenarios.".format(index + 1, len(paths)))

    result_data = {
        "scenario": args.scenario_name,
        "model": "greedy",
        "env": args.env,
        "seed": args.seed,
        "num_scenario_files": len(paths),
        "num_candidates": args.num_candidates,
        "include_zero_candidate": not args.no_zero_candidate,
        "observation_type": args.observation_type,
        "action_mode": args.action_mode,
        "reward_type": args.reward_type,
    }
    result_data.update(aggregate_evaluation(episode_rewards, episode_metrics))

    output_path = result_path(args, PROJECT_ROOT)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(result_data, handle, indent=4)

    logger.info(
        "Final greedy reward for {}: {:.4f} +/- {:.4f}".format(
            args.scenario_name,
            result_data["mean_reward"],
            result_data["std_reward"],
        )
    )
    logger.info("Results saved to {}".format(output_path))


if __name__ == "__main__":
    main()
