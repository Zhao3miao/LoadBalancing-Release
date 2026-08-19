import os
import sys
import numpy as np
import glob
import argparse
import random
import zlib
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

from env.cio_load_balancing_env_real import CIOLoadBalancingEnv
from common.mdp_config import add_mdp_override_args, apply_mdp_overrides
from common.train_offline_utils import load_config, get_scenario_files


def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_stable_seed(base_seed, *parts):
    seed = base_seed & 0xFFFFFFFF
    for part in parts:
        seed = zlib.crc32(str(part).encode("utf-8"), seed)
    return seed & 0xFFFFFFFF


def collect_single_trajectory(task):
    (
        scenario_file,
        args,
        scenario_id,
        scenario_idx,
        environment_sample_idx,
        trajectory_idx,
    ) = task
    config = apply_mdp_overrides(load_config(scenario_file), args)
    env = CIOLoadBalancingEnv(config)
    scenario_seed = make_stable_seed(
        args.seed, scenario_id, scenario_idx, environment_sample_idx
    )
    env.action_space.seed(scenario_seed)
    env.observation_space.seed(scenario_seed)

    obs_list = []
    action_list = []
    reward_list = []
    next_obs_list = []
    rsrp_obs_list = []
    next_rsrp_obs_list = []
    terminal_list = []
    offered_loads_list = []
    served_utilizations_list = []
    required_prbs_list = []

    obs, _ = env.reset()
    rsrp_obs = env._get_rsrp_observation()
    done = False

    while not done:
        action = env.action_space.sample()
        next_obs, reward, done, _, info = env.step(action)

        obs_list.append(obs)
        action_list.append(action)
        reward_list.append(reward)
        next_obs_list.append(next_obs)
        rsrp_obs_list.append(rsrp_obs)
        next_rsrp_obs_list.append(info["rsrp_matrix"].reshape(-1))
        terminal_list.append(done)
        offered_loads_list.append(info["offered_loads"])
        served_utilizations_list.append(info["served_utilizations"])
        required_prbs_list.append(info["required_prbs"])

        obs = next_obs
        rsrp_obs = next_rsrp_obs_list[-1]

    count = len(obs_list)
    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "action": np.asarray(action_list, dtype=np.float32),
        "reward": np.asarray(reward_list, dtype=np.float32),
        "next_obs": np.asarray(next_obs_list, dtype=np.float32),
        "rsrp_obs": np.asarray(rsrp_obs_list, dtype=np.float32),
        "next_rsrp_obs": np.asarray(next_rsrp_obs_list, dtype=np.float32),
        "terminal": np.asarray(terminal_list, dtype=np.float32),
        "offered_loads": np.asarray(offered_loads_list, dtype=np.float32),
        "served_utilizations": np.asarray(served_utilizations_list, dtype=np.float32),
        "required_prbs": np.asarray(required_prbs_list, dtype=np.float32),
        "trajectory_id": np.full(count, trajectory_idx, dtype=np.int64),
        "environment_sample_id": np.full(
            count, environment_sample_idx, dtype=np.int64
        ),
        "scenario_file_index": np.full(count, scenario_idx, dtype=np.int64),
    }


def collect_data_from_scenarios(scenario_files, save_path, args, scenario_id):
    """
    Collects data using a random policy from the given list of scenario files.
    Saves the data to a .npz file.
    """
    num_samples_per_environment = (
        1 if args.num_trajectories is None else args.num_trajectories
    )
    if num_samples_per_environment <= 0:
        raise ValueError("--num_trajectories must be positive.")
    total_trajectories = len(scenario_files) * num_samples_per_environment

    print(
        f"Collecting {num_samples_per_environment} trajectories per environment "
        f"from {len(scenario_files)} environment files "
        f"({total_trajectories} total trajectories)..."
    )
    print(f"Using {args.num_workers} worker process(es).")

    tasks = []
    trajectory_idx = 0
    for scenario_idx, scenario_file in enumerate(scenario_files):
        for environment_sample_idx in range(num_samples_per_environment):
            tasks.append(
                (
                    scenario_file,
                    args,
                    scenario_id,
                    scenario_idx,
                    environment_sample_idx,
                    trajectory_idx,
                )
            )
            trajectory_idx += 1

    if args.num_workers == 1:
        results = [collect_single_trajectory(task) for task in tqdm(tasks)]
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(
                tqdm(
                    executor.map(
                        collect_single_trajectory,
                        tasks,
                        chunksize=args.worker_chunksize,
                    ),
                    total=len(tasks),
                )
            )

    obs_np = np.concatenate([result["obs"] for result in results], axis=0)
    action_np = np.concatenate([result["action"] for result in results], axis=0)
    reward_np = np.concatenate([result["reward"] for result in results], axis=0)
    next_obs_np = np.concatenate([result["next_obs"] for result in results], axis=0)
    rsrp_obs_np = np.concatenate([result["rsrp_obs"] for result in results], axis=0)
    next_rsrp_obs_np = np.concatenate(
        [result["next_rsrp_obs"] for result in results], axis=0
    )
    terminal_np = np.concatenate([result["terminal"] for result in results], axis=0)
    offered_loads_np = np.concatenate([result["offered_loads"] for result in results], axis=0)
    served_utilizations_np = np.concatenate([result["served_utilizations"] for result in results], axis=0)
    required_prbs_np = np.concatenate([result["required_prbs"] for result in results], axis=0)
    trajectory_id_np = np.concatenate(
        [result["trajectory_id"] for result in results], axis=0
    )
    environment_sample_id_np = np.concatenate(
        [result["environment_sample_id"] for result in results], axis=0
    )
    scenario_file_index_np = np.concatenate(
        [result["scenario_file_index"] for result in results], axis=0
    )

    print(f"Collected {len(obs_np)} transitions.")
    print(f"Collected {total_trajectories} trajectories.")
    print(f"Saving to {save_path}...")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(
        save_path,
        obs=obs_np,
        action=action_np,
        reward=reward_np,
        next_obs=next_obs_np,
        rsrp_obs=rsrp_obs_np,
        next_rsrp_obs=next_rsrp_obs_np,
        terminal=terminal_np,
        offered_loads=offered_loads_np,
        served_utilizations=served_utilizations_np,
        required_prbs=required_prbs_np,
        total_prbs=np.array(args.total_prbs, dtype=np.int64),
        trajectory_id=trajectory_id_np,
        environment_sample_id=environment_sample_id_np,
        scenario_file_index=scenario_file_index_np,
        num_trajectories=np.array(total_trajectories, dtype=np.int64),
        num_samples_per_environment=np.array(
            num_samples_per_environment, dtype=np.int64
        ),
        seed=np.array(args.seed, dtype=np.int64),
        observation_type=np.array(args.observation_type),
        action_mode=np.array(args.action_mode),
        delta_scale=np.array(args.delta_scale, dtype=np.float32),
        reward_type=np.array(args.reward_type),
    )
    print("Done.")


def main():
    parser = argparse.ArgumentParser(description="Collect real-scenario offline MLB data")
    parser.add_argument("--scenario_root", default="real_scenarios/scenarios")
    parser.add_argument("--output_root", default="real_scenarios/offline_data")
    parser.add_argument(
        "--scenario_ids",
        nargs="+",
        default=None,
        help="Optional scenario-directory allowlist.",
    )
    parser.add_argument(
        "--max_scenario_files",
        type=int,
        default=None,
        help=(
            "Optional number of sorted YAML environment files to retain per "
            "selected scenario. Used to collect target20 from files 0 and 1."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed_subdir",
        action="store_true",
        help="Save to offline_data/<scenario>/seed_<seed>/data.npz.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip scenarios whose output data.npz already exists.",
    )
    parser.add_argument(
        "--num_trajectories",
        type=int,
        default=None,
        help=(
            "Episode trajectories to collect per environment YAML file. "
            "Defaults to 1, preserving legacy behavior."
        ),
    )
    parser.add_argument(
        "--trajectory_subdir",
        action="store_true",
        help=(
            "Save to seed_<seed>/traj_<num_trajectories>/data.npz, where "
            "num_trajectories is the per-environment sample count."
        ),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of worker processes for trajectory collection.",
    )
    parser.add_argument(
        "--worker_chunksize",
        type=int,
        default=1,
        help="Chunksize passed to multiprocessing executor.map.",
    )
    add_mdp_override_args(parser)
    args = parser.parse_args()
    if args.num_workers <= 0:
        raise ValueError("--num_workers must be positive.")
    if args.worker_chunksize <= 0:
        raise ValueError("--worker_chunksize must be positive.")
    if args.max_scenario_files is not None and args.max_scenario_files <= 0:
        raise ValueError("--max_scenario_files must be positive.")
    set_global_seed(args.seed)

    base_dir = args.scenario_root
    if not os.path.exists(base_dir):
        print(f"Error: Scenario root not found at {base_dir}")
        return

    print(f"Using scenario directory: {base_dir}")
    print(f"Using random seed: {args.seed}")
    print(
        "MDP overrides: "
        f"observation={args.observation_type}, action={args.action_mode}, reward={args.reward_type}"
    )

    all_items = os.listdir(base_dir)
    scenario_ids = sorted(
        [d for d in all_items if os.path.isdir(os.path.join(base_dir, d))]
    )
    if args.scenario_ids is not None:
        requested = set(args.scenario_ids)
        missing = sorted(requested.difference(scenario_ids))
        if missing:
            raise ValueError(
                "Requested scenario directories not found: {}".format(missing)
            )
        scenario_ids = [scenario_id for scenario_id in scenario_ids if scenario_id in requested]

    if not scenario_ids:
        print("No scenario directories found.")
        return

    print(f"Found {len(scenario_ids)} scenarios to process: {scenario_ids}")

    for scenario_id in scenario_ids:
        scenario_dir = os.path.join(base_dir, scenario_id)
        files = sorted(get_scenario_files(scenario_dir, pattern="*.yaml"))
        if args.max_scenario_files is not None:
            files = files[: args.max_scenario_files]
        
        if not files:
            print(f"Skipping {scenario_id}: No .yaml files found.")
            continue

        print(f"\nProcessing scenario: {scenario_id}")
        
        output_dir = os.path.join(args.output_root, scenario_id)
        if args.seed_subdir:
            output_dir = os.path.join(output_dir, f"seed_{args.seed}")
        if args.trajectory_subdir:
            if args.num_trajectories is None:
                raise ValueError("--trajectory_subdir requires --num_trajectories.")
            output_dir = os.path.join(output_dir, f"traj_{args.num_trajectories}")
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "data.npz")

        if args.skip_existing and os.path.exists(save_path):
            print(f"Skipping {scenario_id}: existing data found at {save_path}")
            continue
        
        collect_data_from_scenarios(files, save_path, args, scenario_id)

    print("\nAll data collection completed.")


if __name__ == "__main__":
    main()
