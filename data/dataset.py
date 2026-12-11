"""Offline dataset loading, BS-shared normalization, and history reconstruction."""

import json
from pathlib import Path

import numpy as np
import torch

from models.components import (
    ACTIONS,
    CELLS,
    CIO_HIGH,
    CIO_LOW,
    EPISODE_STEPS,
    OBS,
    RADIO,
    USERS,
    radio_frames,
    updated_cio,
    user_matrix,
)


ENVIRONMENTS = ("real", "synthetic")
SOURCE_FAMILIES = ("BS1_right_BS2_right", "BS2_left_BS3_left")
TARGET_FAMILIES = (
    "BS1_right_BS3_left",
    "BS1_right_BS2_loiter_BS3_left",
    "BS1_right_BS2_right_BS3_left",
)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def normalize_obs(obs, mean=None, std=None):
    if mean is not None and std is not None:
        return (obs - mean) / (std + 1e-8)
    return obs


def fit_bs_shared_statistics(observations):
    """Compute UE-permutation-invariant per-BS RSRP statistics + canonical CIO/assoc scaling."""
    rsrp = observations[:, :RADIO].reshape(-1, CELLS, USERS)
    bs_mean = rsrp.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    bs_std = rsrp.std(axis=(0, 2), dtype=np.float64).astype(np.float32) + 1e-8

    mean = np.zeros(OBS, dtype=np.float32)
    std = np.ones(OBS, dtype=np.float32)
    mean[:RADIO] = np.repeat(bs_mean, USERS)
    std[:RADIO] = np.repeat(bs_std, USERS)
    mean[RADIO:RADIO + ACTIONS] = 0.5
    std[RADIO:RADIO + ACTIONS] = 0.5
    return mean, std


def _resolve_dataset_file(data_root, family, data_seed, configs, archive_configs=None):
    data_root = Path(data_root)
    if archive_configs is not None:
        if configs > archive_configs:
            raise ValueError("Requested configs exceed archive_configs")
        return data_root / family / f"seed_{data_seed}" / f"configs_{archive_configs}" / "data.npz"
    root = data_root / family / f"seed_{data_seed}"
    candidates = []
    for path in root.glob("configs_*/data.npz"):
        count = path.parent.name.split("_", 1)[1]
        if count.isdecimal() and int(count) >= configs and path.is_file():
            candidates.append((int(count), path))
    if not candidates:
        raise FileNotFoundError(f"No dataset covers {configs} configurations in {root}")
    return min(candidates)[1]


def _load_family_chunk(path, first_config, stop_config, data_seed):
    with np.load(path, allow_pickle=False) as raw_data:
        idx = raw_data["scenario_file_index"]
        rows = (idx >= first_config) & (idx < stop_config)
        expected = np.repeat(np.arange(first_config, stop_config), EPISODE_STEPS)
        np.testing.assert_array_equal(idx[rows], expected)
        np.testing.assert_array_equal(raw_data["trajectory_id"][rows], expected)
        np.testing.assert_array_equal(raw_data["terminal"][rows], np.arange(len(expected)) % EPISODE_STEPS == EPISODE_STEPS - 1)
        if int(raw_data["seed"]) != data_seed or int(raw_data["num_samples_per_environment"]) != 1:
            raise ValueError(f"Unexpected dataset metadata in {path}")
        chunk = {
            k: raw_data[k][rows].astype(np.float32)
            for k in ("obs", "action", "reward", "next_obs", "terminal", "offered_loads")
        }
        start = np.arange(len(expected)) % EPISODE_STEPS == 0
        if "current_offered_loads" not in raw_data:
            raise ValueError(f"Missing decision-time current_offered_loads in {path}")
        current_load = raw_data["current_offered_loads"][rows].astype(np.float32)
        if current_load.shape != chunk["offered_loads"].shape or not np.isfinite(current_load).all():
            raise ValueError(f"Invalid pre-action load in {path}")
        np.testing.assert_array_equal(current_load[1:][~start[1:]], chunk["offered_loads"][:-1][~start[1:]])
        return dict(chunk, load=current_load)


def load_training_data(
    data_root,
    configs,
    device,
    *,
    data_seed=42,
    target_data_root=None,
    target_families=None,
    target_configs=0,
    normalization=None,
):
    """Load source (and optional target) offline trajectories and normalize observations."""
    data_root = Path(data_root)
    archive_300 = data_root / SOURCE_FAMILIES[0] / f"seed_{data_seed}" / "configs_300" / "data.npz"
    archive_configs = 300 if archive_300.is_file() else None

    chunks = []
    files = []
    for family in SOURCE_FAMILIES:
        path = _resolve_dataset_file(data_root, family, data_seed, configs, archive_configs=archive_configs)
        files.append(str(path.resolve()))
        chunks.append(_load_family_chunk(path, 0, configs, data_seed))

    if int(target_configs or 0) > 0:
        if target_data_root is None or not target_families:
            raise ValueError("target_configs > 0 requires target_data_root and target_families")
        for family in target_families:
            tpath = _resolve_dataset_file(target_data_root, family, data_seed, int(target_configs))
            files.append(str(tpath.resolve()))
            chunks.append(_load_family_chunk(tpath, 0, int(target_configs), data_seed))

    merged = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    mean, std = fit_bs_shared_statistics(merged["obs"]) if normalization is None else normalization

    obs = normalize_obs(merged["obs"], mean, std)
    after = normalize_obs(merged["next_obs"], mean, std)
    start = np.r_[True, merged["terminal"][:-1].astype(bool)]
    delta = np.zeros_like(obs[:, :RADIO])
    delta[1:] = np.diff(obs[:, :RADIO], axis=0)
    delta[start] = 0.0
    older = np.roll(delta, 1, axis=0)
    older[start] = 0.0

    state = np.concatenate((obs, delta, older), axis=1)
    successor = np.concatenate((after, after[:, :RADIO] - obs[:, :RADIO], delta), axis=1)
    fields = dict(
        state=state,
        successor=successor,
        action=merged["action"],
        reward=merged["reward"].reshape(-1, 1),
        done=merged["terminal"].reshape(-1, 1),
        raw=merged["obs"],
        next_raw=merged["next_obs"],
        load=merged["load"],
        next_load=merged["offered_loads"],
    )
    tensors = {k: torch.as_tensor(v, device=device) for k, v in fields.items()}
    return tensors, mean, std, files


def replay_histories(data, history):
    """Build H-frame causal RSRP-difference history states for current and successor transitions."""
    state, successor = data["state"], data["successor"]
    if history == 1:
        return state[:, :OBS], successor[:, :OBS]
    first = data["done"][:, 0].roll(1).bool()
    first[0] = True
    deltas = [state[:, OBS:OBS + RADIO]]
    for _ in range(history - 2):
        deltas.append(deltas[-1].roll(1, dims=0).masked_fill(first[:, None], 0.0))
    current = torch.cat((state[:, :OBS], *deltas), dim=1)
    next_state = torch.cat((successor[:, :OBS + RADIO], *deltas[:-1]), dim=1)
    return current, next_state


def prepare_physics(data, history, *, include_history_state=False):
    """Extract logged next-RSRP and next-association supervision targets and verify CIO physics."""
    raw = data["raw"]
    next_raw = data["next_raw"]
    target = user_matrix(next_raw[:, RADIO + ACTIONS:OBS]).argmax(dim=-1)
    future = user_matrix(next_raw[:, :RADIO])

    updated = updated_cio(raw, data["action"])
    logged = next_raw[:, RADIO:RADIO + ACTIONS] * (CIO_HIGH - CIO_LOW) + CIO_LOW
    if not torch.allclose(updated, logged, rtol=0.0, atol=3e-6):
        max_err = (updated - logged).abs().max().item()
        raise ValueError(f"Logged CIO disagrees with applied action (max error {max_err:.3g})")

    hist_state, _ = replay_histories(data, history)
    physics = dict(
        frames=radio_frames(hist_state),
        future=future,
        target=target,
    )
    if include_history_state:
        physics["history_state"] = hist_state
    return physics
