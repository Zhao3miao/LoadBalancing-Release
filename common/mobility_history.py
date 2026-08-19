from collections import deque
import os

import numpy as np
from parl.utils import logger

from common.offline_datasets import structured_observation_slices
from common.train_offline_utils import (
    normalize_obs,
    normalize_reward,
    stratified_ratio_indices,
)


def mobility_history_observation_dim(base_obs_dim, action_dim, history_len):
    """Return current observation + RSRP deltas + delta-validity mask size."""
    history_len = int(history_len)
    if history_len < 1:
        raise ValueError("history_len must be at least 1")
    slices = structured_observation_slices(base_obs_dim, action_dim)
    rsrp_dim = slices["rsrp"].stop - slices["rsrp"].start
    num_deltas = history_len - 1
    return int(base_obs_dim) + num_deltas * rsrp_dim + num_deltas


class MobilityHistory:
    def __init__(self, base_obs_dim, action_dim, history_len):
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        self.history_len = int(history_len)
        if self.history_len < 1:
            raise ValueError("history_len must be at least 1")
        slices = structured_observation_slices(
            self.base_obs_dim, self.action_dim
        )
        self.rsrp_slice = slices["rsrp"]
        self.rsrp_dim = self.rsrp_slice.stop - self.rsrp_slice.start
        self.num_deltas = self.history_len - 1
        self.output_dim = mobility_history_observation_dim(
            self.base_obs_dim, self.action_dim, self.history_len
        )
        self.reset()

    def reset(self):
        self._last_rsrp = None
        self._deltas = deque(maxlen=self.num_deltas)

    def _compose(self, normalized_observation, deltas):
        observation = np.asarray(normalized_observation, dtype=np.float32)
        if observation.shape != (self.base_obs_dim,):
            raise ValueError(
                "Expected current observation shape ({},), got {}".format(
                    self.base_obs_dim, tuple(observation.shape)
                )
            )

        delta_array = np.zeros(
            (self.num_deltas, self.rsrp_dim), dtype=np.float32
        )
        validity = np.zeros(self.num_deltas, dtype=np.float32)
        available = (
            list(deltas)[-self.num_deltas :]
            if self.num_deltas > 0
            else []
        )
        if available:
            start = self.num_deltas - len(available)
            delta_array[start:] = np.asarray(available, dtype=np.float32)
            validity[start:] = 1.0
        augmented = np.concatenate(
            [observation, delta_array.reshape(-1), validity], axis=0
        ).astype(np.float32, copy=False)
        if augmented.shape != (self.output_dim,):
            raise AssertionError("Unexpected history observation dimension")
        return augmented

    def observe(self, normalized_observation):
        observation = np.asarray(normalized_observation, dtype=np.float32)
        current_rsrp = observation[self.rsrp_slice]
        if self._last_rsrp is not None:
            self._deltas.append(
                (current_rsrp - self._last_rsrp).astype(np.float32, copy=False)
            )
        self._last_rsrp = current_rsrp.copy()
        return self._compose(observation, self._deltas)

    def preview(self, normalized_next_observation):
        if self._last_rsrp is None:
            raise RuntimeError("observe must be called before preview")
        next_observation = np.asarray(
            normalized_next_observation, dtype=np.float32
        )
        next_rsrp = next_observation[self.rsrp_slice]
        preview_deltas = list(self._deltas)
        preview_deltas.append(
            (next_rsrp - self._last_rsrp).astype(np.float32, copy=False)
        )
        return self._compose(next_observation, preview_deltas)


def _trajectory_key_arrays(data):
    keys = []
    for name in (
        "scenario_file_index",
        "environment_sample_id",
        "trajectory_id",
    ):
        if name in data.files:
            keys.append(np.asarray(data[name]).reshape(-1))
    return keys


def _trajectory_key(key_arrays, index):
    if not key_arrays:
        return (0,)
    return tuple(int(values[index]) for values in key_arrays)


def load_mobility_history_data_to_agent(
    agent,
    data_paths,
    ratio=1.0,
    obs_mean=None,
    obs_std=None,
    stratify_key=None,
    reward_scale=10.0,
    history_len=8,
):
    """Load mobility history transitions without crossing trajectory boundaries."""
    total_transitions = 0
    base_obs_dim = int(len(obs_mean))
    action_dim = int(agent.action_dim)

    for path in data_paths:
        if not os.path.exists(path):
            logger.info("Warning: Data file not found: {}".format(path))
            continue

        logger.info("Loading mobility history data from {}...".format(path))
        with np.load(path, allow_pickle=False) as data:
            obs = normalize_obs(
                np.asarray(data["obs"]), mean=obs_mean, std=obs_std
            ).astype(np.float32, copy=False)
            next_obs = normalize_obs(
                np.asarray(data["next_obs"]), mean=obs_mean, std=obs_std
            ).astype(np.float32, copy=False)
            action = np.asarray(data["action"], dtype=np.float32)
            reward = normalize_reward(
                np.asarray(data["reward"]), reward_scale=reward_scale
            )
            terminal = np.asarray(data["terminal"])
            use_indices = stratified_ratio_indices(
                data, ratio, stratify_key=stratify_key
            )
            key_arrays = _trajectory_key_arrays(data)

        if obs.shape[1] != base_obs_dim:
            raise ValueError(
                "Observation dimension {} does not match normalizer {}".format(
                    obs.shape[1], base_obs_dim
                )
            )
        selected = np.zeros(len(obs), dtype=np.bool_)
        selected[use_indices] = True
        builders = {}

        logger.info(
            "Using {}/{} transitions (Ratio: {}, history_len={})".format(
                len(use_indices), len(obs), ratio, history_len
            )
        )
        for index in range(len(obs)):
            key = _trajectory_key(key_arrays, index)
            builder = builders.get(key)
            if builder is None:
                builder = MobilityHistory(
                    base_obs_dim, action_dim, history_len
                )
                builders[key] = builder

            augmented_obs = builder.observe(obs[index])
            augmented_next_obs = builder.preview(next_obs[index])
            if selected[index]:
                agent.append(
                    augmented_obs,
                    action[index],
                    reward[index],
                    augmented_next_obs,
                    terminal[index],
                )
                total_transitions += 1

            if bool(terminal[index]):
                builders.pop(key, None)

        logger.info(
            "Reward Stats - Min: {:.4f}, Max: {:.4f}, Mean: {:.4f}".format(
                reward.min(), reward.max(), reward.mean()
            )
        )

    logger.info(
        "Loaded {} mobility history transitions into ReplayBuffer.".format(
            total_transitions
        )
    )
    logger.info("Current Buffer Size: {}".format(agent.replay_buffer.size()))


def load_mobility_history_dataset_bundle_to_agent(
    agent,
    bundle,
    obs_mean,
    obs_std,
    reward_scale=10.0,
    history_len=8,
):
    """Load source and target roles in the canonical order."""
    for role in bundle.roles():
        if not role.enabled:
            logger.info(
                "Skipping dataset role '{}' because its replay ratio is 0.".format(
                    role.name
                )
            )
            continue
        logger.info(
            "Loading role '{}' with ratio {} from {} path(s).".format(
                role.name, role.ratio, len(role.paths)
            )
        )
        load_mobility_history_data_to_agent(
            agent,
            list(role.paths),
            ratio=role.ratio,
            obs_mean=obs_mean,
            obs_std=obs_std,
            stratify_key=role.stratify_key,
            reward_scale=reward_scale,
            history_len=history_len,
        )


class MobilityHistoryObservationAdapter:
    def __init__(
        self,
        obs_mean,
        obs_std,
        base_obs_dim,
        action_dim,
        history_len=8,
        delta_permutation=None,
        zero_delta_history=False,
    ):
        self.obs_mean = np.asarray(obs_mean)
        self.obs_std = np.asarray(obs_std)
        self.history = MobilityHistory(
            base_obs_dim, action_dim, history_len
        )
        self.delta_permutation = None
        self.zero_delta_history = bool(zero_delta_history)
        if delta_permutation is not None:
            permutation = np.asarray(delta_permutation, dtype=np.int64)
            expected = np.arange(self.history.num_deltas, dtype=np.int64)
            if permutation.shape != expected.shape or not np.array_equal(
                np.sort(permutation), expected
            ):
                raise ValueError("delta_permutation must permute all history deltas")
            self.delta_permutation = permutation

    def reset(self):
        self.history.reset()

    def transform(self, observation):
        normalized = normalize_obs(
            np.asarray(observation), mean=self.obs_mean, std=self.obs_std
        ).astype(np.float32, copy=False)
        augmented = self.history.observe(normalized)
        if self.delta_permutation is None and not self.zero_delta_history:
            return augmented
        start = self.history.base_obs_dim
        stop = start + self.history.num_deltas * self.history.rsrp_dim
        deltas = augmented[start:stop].reshape(
            self.history.num_deltas, self.history.rsrp_dim
        ).copy()
        validity = augmented[stop:].copy()
        if self.zero_delta_history:
            augmented[start:stop] = 0.0
        else:
            augmented[start:stop] = deltas[self.delta_permutation].reshape(-1)
            augmented[stop:] = validity[self.delta_permutation]
        return augmented
