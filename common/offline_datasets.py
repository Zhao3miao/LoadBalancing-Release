from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


RATIO_ROLES = ("source", "target")


def validate_replay_ratios(ratios):
    """Return source/target replay ratios after validating the contract."""
    if len(ratios) != 2:
        raise ValueError("--ratio must contain exactly two values: source target")
    parsed = tuple(float(value) for value in ratios)
    if any(value < 0.0 for value in parsed):
        raise ValueError("--ratio values must be non-negative")
    return parsed


def target_dataset_role(support_fraction):
    """Return a stable human-readable role such as target20 or target100."""
    percentage = int(round(float(support_fraction) * 100.0))
    return "target{}".format(percentage)


def offline_data_path(
    project_root,
    env_dir,
    scenario,
    data_seed=None,
    data_subdir=None,
    filename="data.npz",
    offline_data_root=None,
):
    """Build a dataset path using the legacy directory layout."""
    if offline_data_root is not None:
        parts = [str(offline_data_root), scenario]
    else:
        offline_dir = os.environ.get("OFFLINE_DATA_DIR", "offline_data")
        parts = [str(project_root), env_dir, offline_dir, scenario]
    if data_seed is not None:
        parts.append("seed_{}".format(data_seed))
    if data_subdir is not None:
        parts.append(data_subdir)
    parts.append(filename)
    return os.path.join(*parts)


def _scalar_float(data, key):
    if key not in data.files:
        return None
    value = np.asarray(data[key]).reshape(-1)
    if value.size == 0:
        return None
    return float(value[0])


def infer_target_support_fraction(path, replay_ratio):
    """Prefer materialised-subset metadata, then fall back to replay ratio."""
    if path and os.path.exists(path):
        with np.load(path, allow_pickle=False) as data:
            stored = _scalar_float(data, "target_environment_ratio")
        if stored is not None:
            return stored
    if float(replay_ratio) <= 0.0:
        return 1.0
    return float(replay_ratio)


def npz_row_count(path):
    with np.load(path, allow_pickle=False) as data:
        if "obs" not in data.files:
            raise ValueError("{} has no obs array".format(path))
        return int(len(data["obs"]))


@dataclass(frozen=True)
class DatasetRole:
    name: str
    paths: Tuple[str, ...]
    ratio: float
    scenarios: Tuple[str, ...] = ()
    stratify_key: Optional[str] = None

    @property
    def enabled(self):
        return self.ratio > 0.0


@dataclass(frozen=True)
class OfflineDatasetBundle:
    environment: str
    train_scenarios: Tuple[str, ...]
    test_scenario: str
    data_seed: Optional[int]
    data_subdir: Optional[str]
    source: DatasetRole
    target: DatasetRole
    missing_source_paths: Tuple[str, ...] = ()

    @property
    def ratios(self):
        return (self.source.ratio, self.target.ratio)

    def roles(self):
        return (self.source, self.target)

    def missing_required_paths(self):
        missing = []
        for role in (self.target,):
            if not role.enabled:
                continue
            missing.extend(path for path in role.paths if not os.path.exists(path))
        return tuple(missing)

    def to_manifest(self):
        role_entries = {}
        for role in self.roles():
            datasets = []
            for index, path in enumerate(role.paths):
                entry = {
                    "path": str(Path(path).resolve()),
                    "exists": os.path.exists(path),
                }
                if index < len(role.scenarios):
                    entry["scenario"] = role.scenarios[index]
                if entry["exists"]:
                    with np.load(path, allow_pickle=False) as data:
                        entry["rows"] = int(len(data["obs"]))
                        if "selected_scenario_file_indices" in data.files:
                            entry["selected_environment_indices"] = [
                                int(value)
                                for value in np.asarray(
                                    data["selected_scenario_file_indices"]
                                ).reshape(-1)
                            ]
                        stored_ratio = _scalar_float(
                            data, "target_environment_ratio"
                        )
                        if stored_ratio is not None:
                            entry["target_support_fraction"] = stored_ratio
                datasets.append(entry)
            role_entries[role.name] = {
                "ratio": role.ratio,
                "stratify_key": role.stratify_key,
                "datasets": datasets,
            }
        return {
            "schema_version": 1,
            "ratio_order": list(RATIO_ROLES),
            "environment": self.environment,
            "train_scenarios": list(self.train_scenarios),
            "test_scenario": self.test_scenario,
            "data_seed": self.data_seed,
            "data_subdir": self.data_subdir,
            "roles": role_entries,
            "missing_source_paths": [
                str(Path(path).resolve()) for path in self.missing_source_paths
            ],
        }


def resolve_offline_datasets(
    project_root,
    env,
    train_scenarios,
    test_scenario,
    ratios,
    data_seed=None,
    data_subdir=None,
    offline_data_root=None,
):
    """Resolve one run without changing the legacy on-disk layout."""
    source_ratio, target_ratio = validate_replay_ratios(ratios)
    env_dir = env + "_scenarios"
    scenarios = tuple(train_scenarios)

    all_source_paths = tuple(
        offline_data_path(
            project_root,
            env_dir,
            scenario,
            data_seed=data_seed,
            data_subdir=data_subdir,
            offline_data_root=offline_data_root,
        )
        for scenario in scenarios
    )
    resolved_source = tuple(
        (scenario, path)
        for scenario, path in zip(scenarios, all_source_paths)
        if os.path.exists(path)
    )
    source_scenarios = tuple(item[0] for item in resolved_source)
    source_paths = tuple(item[1] for item in resolved_source)
    missing_source_paths = tuple(
        path for path in all_source_paths if not os.path.exists(path)
    )

    target_path = offline_data_path(
        project_root,
        env_dir,
        test_scenario,
        data_seed=data_seed,
        data_subdir=data_subdir,
        offline_data_root=offline_data_root,
    )
    support_fraction = infer_target_support_fraction(target_path, target_ratio)
    target_name = target_dataset_role(support_fraction)

    return OfflineDatasetBundle(
        environment=env,
        train_scenarios=scenarios,
        test_scenario=test_scenario,
        data_seed=data_seed,
        data_subdir=data_subdir,
        source=DatasetRole(
            "source", source_paths, source_ratio, scenarios=source_scenarios
        ),
        target=DatasetRole(
            target_name,
            (target_path,),
            target_ratio,
            scenarios=(test_scenario,),
        ),
        missing_source_paths=missing_source_paths,
    )


def structured_observation_slices(obs_dim, action_dim):
    """Infer the canonical RSRP/CIO/association observation layout."""
    obs_dim = int(obs_dim)
    action_dim = int(action_dim)
    num_base_stations = int(round((1.0 + math.sqrt(1.0 + 4.0 * action_dim)) / 2.0))
    if num_base_stations * (num_base_stations - 1) != action_dim:
        raise ValueError(
            "Cannot infer base-station count from action_dim={}".format(action_dim)
        )

    paired_state_dim = obs_dim - action_dim
    if paired_state_dim <= 0 or paired_state_dim % 2 != 0:
        raise ValueError(
            "Observation dim {} is incompatible with the structured layout "
            "RSRP + CIO + association (action_dim={}). Regenerate the "
            "offline data with the current environment.".format(obs_dim, action_dim)
        )
    rsrp_dim = paired_state_dim // 2
    if rsrp_dim % num_base_stations != 0:
        raise ValueError(
            "Inferred RSRP dim {} is not divisible by {} base stations".format(
                rsrp_dim, num_base_stations
            )
        )

    start = 0
    slices = {}
    for component, size in (
        ("rsrp", rsrp_dim),
        ("cio", action_dim),
        ("association", rsrp_dim),
    ):
        slices[component] = slice(start, start + size)
        start += size
    if start != obs_dim:
        raise AssertionError("Structured observation layout does not cover obs_dim")
    return slices


def observation_statistics(bundle):
    """Compute the canonical structured-observation normalization.

    Source observations are included in full.  The target contribution uses
    the leading replay-ratio fraction.

    Each RSRP BS--UE link is standardized with its own observed-data mean and
    standard deviation.  The environment emits CIO in [0, 1], so mean=0.5
    and std=0.5 map it deterministically to [-1, 1].  Association one-hot
    values remain unchanged with mean=0 and std=1.
    """
    if not bundle.source.paths:
        raise ValueError("No valid source datasets were resolved")

    observations = []
    obs_dim = None
    action_dim = None
    for index, path in enumerate(bundle.source.paths):
        with np.load(path, allow_pickle=False) as data:
            observations.append(np.asarray(data["obs"]))
            if index == 0:
                obs_dim = int(data["obs"].shape[1])
                action_dim = int(data["action"].shape[1])

    if bundle.target.enabled and bundle.target.paths:
        target_path = bundle.target.paths[0]
        if os.path.exists(target_path):
            with np.load(target_path, allow_pickle=False) as data:
                use_count = int(len(data["obs"]) * bundle.target.ratio)
                observations.append(np.asarray(data["obs"][:use_count]))

    combined = np.concatenate(observations, axis=0)
    slices = structured_observation_slices(obs_dim, action_dim)
    rsrp_values = combined[:, slices["rsrp"]]
    rsrp_mean = rsrp_values.mean(axis=0)
    rsrp_std = rsrp_values.std(axis=0) + 1e-8

    mean = np.zeros(obs_dim, dtype=np.float32)
    std = np.ones(obs_dim, dtype=np.float32)
    mean[slices["rsrp"]] = rsrp_mean
    std[slices["rsrp"]] = rsrp_std
    mean[slices["cio"]] = 0.5
    std[slices["cio"]] = 0.5
    return obs_dim, action_dim, mean, std


def user_permutation_invariant_observation_statistics(bundle):
    """Compute normalization that commutes with permutations of the UE axis.

    The canonical normalizer above keeps one RSRP mean/std pair per BS--UE
    column.  That is useful for the flat MLP baseline, but the column-specific
    constants themselves identify a UE slot.  A user-set encoder instead needs
    one shared RSRP mean/std pair per base station, repeated over all users.
    CIO and association retain the canonical deterministic normalization.
    """
    if not bundle.source.paths:
        raise ValueError("No valid source datasets were resolved")

    observations = []
    obs_dim = None
    action_dim = None
    for index, path in enumerate(bundle.source.paths):
        with np.load(path, allow_pickle=False) as data:
            observations.append(np.asarray(data["obs"]))
            if index == 0:
                obs_dim = int(data["obs"].shape[1])
                action_dim = int(data["action"].shape[1])

    if bundle.target.enabled and bundle.target.paths:
        target_path = bundle.target.paths[0]
        if os.path.exists(target_path):
            with np.load(target_path, allow_pickle=False) as data:
                use_count = int(len(data["obs"]) * bundle.target.ratio)
                observations.append(np.asarray(data["obs"][:use_count]))

    combined = np.concatenate(observations, axis=0)
    slices = structured_observation_slices(obs_dim, action_dim)
    num_base_stations = int(
        round((1.0 + math.sqrt(1.0 + 4.0 * action_dim)) / 2.0)
    )
    rsrp_dim = slices["rsrp"].stop - slices["rsrp"].start
    num_users = rsrp_dim // num_base_stations
    rsrp = combined[:, slices["rsrp"]].reshape(
        -1, num_base_stations, num_users
    )
    bs_mean = rsrp.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    bs_std = rsrp.std(axis=(0, 2), dtype=np.float64).astype(np.float32) + 1e-8

    mean = np.zeros(obs_dim, dtype=np.float32)
    std = np.ones(obs_dim, dtype=np.float32)
    mean[slices["rsrp"]] = np.repeat(bs_mean, num_users)
    std[slices["rsrp"]] = np.repeat(bs_std, num_users)
    mean[slices["cio"]] = 0.5
    std[slices["cio"]] = 0.5
    return obs_dim, action_dim, mean, std


def write_dataset_manifest(bundle, path, extra=None):
    """Write the exact dataset composition used by an offline-RL run."""
    manifest = bundle.to_manifest()
    if extra:
        manifest["run"] = dict(extra)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return destination
