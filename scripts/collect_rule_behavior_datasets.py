"""Collect one offline trajectory per source scenario under each selected behavior policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import zlib

import numpy as np
import yaml

from common.mdp_config import add_mdp_override_args, apply_mdp_overrides
from common.rule_mlb import LoadProportionalMLB, NoisyBehaviorPolicy, ThresholdStepMLB
from env.cio_load_balancing_env import CIOLoadBalancingEnv as SynEnv
from env.cio_load_balancing_env_real import CIOLoadBalancingEnv as RealEnv


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = ("BS1_right_BS2_right", "BS2_left_BS3_left")
STEPS = 100
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

POLICY_PRESETS = {
    "random": dict(kind="random"),
    "rule_subopt": dict(kind="proportional", gain=0.5, deadband=0.10, noise_std=0.25),
    "rule_expert": dict(kind="proportional", gain=4.0, deadband=0.05, noise_std=0.10),
    "step_cons": dict(kind="threshold_step", step_size=0.5, deadband=0.10, noise_std=0.20),
    "step_aggr": dict(kind="threshold_step", step_size=1.0, deadband=0.10, noise_std=0.10),
}


def make_stable_seed(base_seed, *parts):
    seed = base_seed & 0xFFFFFFFF
    for part in parts:
        seed = zlib.crc32(str(part).encode("utf-8"), seed)
    return seed & 0xFFFFFFFF


def _index_of_yaml(path):
    return int(path.stem.rsplit("_", 1)[1])


def resolve_source_yaml_paths(env_tag, family, count=50, *, scenario_root=None, start_index=0):
    if env_tag not in ("real", "synthetic_gm"):
        raise ValueError(f"Unsupported env_tag={env_tag!r}")
    directory = (scenario_root or PROJECT / "scenarios/source") / env_tag / family
    by_index = {_index_of_yaml(path): path for path in directory.glob("*.yaml")}
    wanted = range(start_index, start_index + count)
    missing = [index for index in wanted if index not in by_index]
    if missing:
        raise FileNotFoundError(f"Missing scenario indices {missing} in {directory}")
    return [by_index[index] for index in wanted]


def _collect_one(task):
    env_tag, yaml_path, family, idx, policy_name, preset, args_dict = task
    with open(yaml_path, "r", encoding="utf-8") as fp:
        raw_cfg = yaml.load(fp, Loader=YAML_LOADER)
    config = apply_mdp_overrides(raw_cfg, argparse.Namespace(**args_dict))
    EnvCls = RealEnv if env_tag == "real" else SynEnv
    env = EnvCls(config)

    traj_seed = make_stable_seed(args_dict["seed"], policy_name, env_tag, family, idx)
    env.action_space.seed(traj_seed)
    env.observation_space.seed(traj_seed)
    rng = np.random.default_rng(traj_seed)
    kind = preset["kind"]
    if kind == "random":
        ctrl = None
    elif kind == "proportional":
        ctrl = NoisyBehaviorPolicy(
            LoadProportionalMLB(preset["gain"], preset["deadband"]),
            noise_std=preset["noise_std"],
            seed=traj_seed,
        )
    elif kind == "threshold_step":
        ctrl = NoisyBehaviorPolicy(
            ThresholdStepMLB(preset["step_size"], preset["deadband"]),
            noise_std=preset["noise_std"],
            seed=traj_seed,
        )
    else:
        raise ValueError(f"Unknown preset kind: {kind!r}")

    obs_list, action_list, reward_list, next_obs_list = [], [], [], []
    rsrp_obs_list, next_rsrp_obs_list, terminal_list = [], [], []
    current_loads_list, offered_loads_list = [], []
    served_utils_list, required_prbs_list = [], []

    obs, _ = env.reset()
    rsrp_obs = env._get_rsrp_observation()
    current_load = np.array(
        [bs["resource_utilization"] for bs in env.base_stations], dtype=np.float32
    )
    done = False

    while not done:
        if ctrl is None:
            action = rng.uniform(-1.0, 1.0, size=(env.action_dim,)).astype(np.float32)
        else:
            action = ctrl.act(current_load)
        next_obs, reward, done, _, info = env.step(action)

        obs_list.append(obs)
        action_list.append(action)
        reward_list.append(reward)
        next_obs_list.append(next_obs)
        rsrp_obs_list.append(rsrp_obs)
        next_rsrp_obs_list.append(info["rsrp_matrix"].reshape(-1))
        terminal_list.append(done)
        current_loads_list.append(current_load)
        offered_loads_list.append(info["offered_loads"])
        served_utils_list.append(info["served_utilizations"])
        required_prbs_list.append(info["required_prbs"])

        obs = next_obs
        rsrp_obs = next_rsrp_obs_list[-1]
        current_load = info["offered_loads"]

    count = len(obs_list)
    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "action": np.asarray(action_list, dtype=np.float32),
        "reward": np.asarray(reward_list, dtype=np.float32),
        "next_obs": np.asarray(next_obs_list, dtype=np.float32),
        "rsrp_obs": np.asarray(rsrp_obs_list, dtype=np.float32),
        "next_rsrp_obs": np.asarray(next_rsrp_obs_list, dtype=np.float32),
        "terminal": np.asarray(terminal_list, dtype=np.float32),
        "current_offered_loads": np.asarray(current_loads_list, dtype=np.float32),
        "offered_loads": np.asarray(offered_loads_list, dtype=np.float32),
        "served_utilizations": np.asarray(served_utils_list, dtype=np.float32),
        "required_prbs": np.asarray(required_prbs_list, dtype=np.float32),
        "trajectory_id": np.full(count, idx, dtype=np.int64),
        "environment_sample_id": np.zeros(count, dtype=np.int64),
        "scenario_file_index": np.full(count, idx, dtype=np.int64),
    }


def validate_npz(path, configs, seed):
    expected = np.repeat(np.arange(configs), STEPS)
    terminals = np.arange(len(expected)) % STEPS == STEPS - 1
    with np.load(path, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["scenario_file_index"], expected)
        np.testing.assert_array_equal(d["trajectory_id"], expected)
        np.testing.assert_array_equal(d["environment_sample_id"], np.zeros_like(expected))
        np.testing.assert_array_equal(d["terminal"], terminals)
        assert int(d["num_trajectories"]) == configs
        assert int(d["num_samples_per_environment"]) == 1
        assert int(d["seed"]) == seed
        assert d["obs"].shape == d["next_obs"].shape == (len(expected), 306)
        assert d["action"].shape == (len(expected), 6)
        assert d["current_offered_loads"].shape == (len(expected), 3)
        np.testing.assert_array_equal(
            d["next_obs"][:-1][~terminals[:-1]], d["obs"][1:][~terminals[:-1]]
        )
        np.testing.assert_array_equal(
            d["offered_loads"][:-1][~terminals[:-1]],
            d["current_offered_loads"][1:][~terminals[:-1]],
        )
        np.testing.assert_array_equal(d["rsrp_obs"], d["obs"][:, :150])
        np.testing.assert_array_equal(d["next_rsrp_obs"], d["next_obs"][:, :150])
        assert np.abs(d["action"]).max() <= 1.0 + 1e-6
        acts = d["action"]
        cios = d["next_obs"][:, 150:156] * 12.0 - 6.0
        lstd = np.std(d["offered_loads"], axis=1)
        ep_cost = -d["reward"].reshape(configs, STEPS).sum(axis=1).mean()
        asym_sd = float(
            np.std(
                np.concatenate(
                    [acts[:, 0] + acts[:, 2], acts[:, 1] + acts[:, 4], acts[:, 3] + acts[:, 5]]
                )
            )
        )
        return {
            "mean_source_episode_cost": round(float(ep_cost), 4),
            "mean_abs_action": round(float(np.abs(acts).mean()), 4),
            "action_sat_frac": round(float(np.mean(np.abs(acts) >= 0.99)), 4),
            "asym_action_std": round(asym_sd, 4),
            "mean_abs_cio_db": round(float(np.abs(cios).mean()), 4),
            "mean_load_std": round(float(lstd.mean()), 4),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--configs", type=int, default=300)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(SOURCE),
        help="Scenario family names to collect (default: Source A and B).",
    )
    parser.add_argument(
        "--source-scenario-root",
        type=Path,
        help="Read numbered Source YAMLs from <root>/<environment>/<source-scenario>.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=list(POLICY_PRESETS.keys()),
        default=["rule_expert"],
    )
    parser.add_argument(
        "--envs",
        nargs="+",
        choices=["real", "synthetic_gm"],
        default=["real", "synthetic_gm"],
    )
    add_mdp_override_args(parser)
    args = parser.parse_args()
    if args.shortfall_weight is None:
        args.shortfall_weight = float(args.reward_type == "structured_mlb_tp")

    args_dict = {
        "seed": args.seed,
        "observation_type": "structured",
        "action_mode": "delta",
        "delta_scale": args.delta_scale,
        "reward_type": args.reward_type,
        "total_prbs": args.total_prbs,
        "prb_bandwidth": args.prb_bandwidth,
        "user_demand_bps": args.user_demand_bps,
        "load_weight": args.load_weight,
        "shortfall_weight": args.shortfall_weight,
        "handover_weight": args.handover_weight,
    }

    summary = {}
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        for policy_name in args.policies:
            preset = POLICY_PRESETS[policy_name]
            summary[policy_name] = {"preset": preset, "envs": {}}
            for env_tag in args.envs:
                env_root = args.output_root / policy_name / env_tag
                env_summary = {}
                for family in args.families:
                    paths = resolve_source_yaml_paths(
                        env_tag, family, args.configs,
                        scenario_root=args.source_scenario_root,
                        start_index=args.start_index,
                    )
                    tasks = [
                        (env_tag, str(p), family, idx, policy_name, preset, args_dict)
                        for idx, p in enumerate(paths)
                    ]
                    results = list(pool.map(_collect_one, tasks, chunksize=2))
                    save_path = (
                        env_root
                        / "offline_data"
                        / family
                        / f"seed_{args.seed}"
                        / f"configs_{args.configs}"
                        / "data.npz"
                    )
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    fields = {}
                    for key in (
                        "obs",
                        "action",
                        "reward",
                        "next_obs",
                        "rsrp_obs",
                        "next_rsrp_obs",
                        "terminal",
                        "current_offered_loads",
                        "offered_loads",
                        "served_utilizations",
                        "required_prbs",
                        "trajectory_id",
                        "environment_sample_id",
                        "scenario_file_index",
                    ):
                        fields[key] = np.concatenate([r[key] for r in results], axis=0)
                    fields["total_prbs"] = np.array(args.total_prbs, dtype=np.int64)
                    fields["num_trajectories"] = np.array(args.configs, dtype=np.int64)
                    fields["num_samples_per_environment"] = np.array(1, dtype=np.int64)
                    fields["seed"] = np.array(args.seed, dtype=np.int64)
                    np.savez(save_path, **fields)
                    stats = validate_npz(save_path, args.configs, args.seed)
                    env_summary[family] = stats
                    print(
                        f"[OK] {policy_name:12s} | {env_tag:12s} | {family:20s} | "
                        f"src_cost={stats['mean_source_episode_cost']:5.2f} "
                        f"|a|={stats['mean_abs_action']:.2f} sat={stats['action_sat_frac']:.2f} "
                        f"asym_sd={stats['asym_action_std']:.2f} |cio|={stats['mean_abs_cio_db']:.2f}",
                        flush=True,
                    )
                summary[policy_name]["envs"][env_tag] = env_summary
                manifest = {
                    "policy": policy_name,
                    "preset": preset,
                    "env": env_tag,
                    "configs": args.configs,
                    "start_index": args.start_index,
                    "families": list(args.families),
                    "seed": args.seed,
                    "mdp": args_dict,
                    "datasets": env_summary,
                }
                (env_root / "collection_manifest.json").write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )

    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"All rule-behavior datasets validated and saved to {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
