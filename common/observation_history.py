from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationHistorySpec:
    raw_obs_dim: int
    history_length: int

    @property
    def frame_obs_dim(self):
        return self.raw_obs_dim

    @property
    def history_obs_dim(self):
        return self.history_length * self.raw_obs_dim + self.history_length


def make_observation_history_spec(raw_obs_dim, history_length):
    raw_obs_dim = int(raw_obs_dim)
    history_length = int(history_length)
    if raw_obs_dim <= 0:
        raise ValueError("raw_obs_dim must be positive")
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    return ObservationHistorySpec(
        raw_obs_dim=raw_obs_dim,
        history_length=history_length,
    )


def normalize_observations(observations, mean, std):
    observations = np.asarray(observations, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return ((observations - mean) / (std + 1e-8)).astype(np.float32)


def pack_observation_history(frames, spec):
    frames = list(frames)[-spec.history_length :]
    history = np.zeros(
        (spec.history_length, spec.raw_obs_dim), dtype=np.float32
    )
    mask = np.zeros(spec.history_length, dtype=np.float32)
    if frames:
        stacked = np.asarray(frames, dtype=np.float32)
        expected = (len(frames), spec.raw_obs_dim)
        if stacked.shape != expected:
            raise ValueError(
                "Expected observation history shape {}, got {}".format(
                    expected, stacked.shape
                )
            )
        history[-len(frames) :] = stacked
        mask[-len(frames) :] = 1.0
    return np.concatenate([history.reshape(-1), mask]).astype(np.float32)


def build_observation_history_transitions(data, mean, std, spec):
    """Build transition histories without crossing episode boundaries."""
    normalized_obs = normalize_observations(data["obs"], mean, std)
    normalized_next_obs = normalize_observations(data["next_obs"], mean, std)
    terminal = np.asarray(data["terminal"]).reshape(-1)
    count = len(normalized_obs)
    expected_shape = (count, spec.raw_obs_dim)
    if normalized_obs.shape != expected_shape:
        raise ValueError(
            "Expected observation shape {}, got {}".format(
                expected_shape, normalized_obs.shape
            )
        )
    if normalized_next_obs.shape != expected_shape or len(terminal) != count:
        raise ValueError("Offline transition arrays have inconsistent shapes")

    trajectory_ids = None
    if "trajectory_id" in data.files:
        trajectory_ids = np.asarray(data["trajectory_id"]).reshape(-1)
        if len(trajectory_ids) != count:
            raise ValueError("trajectory_id length does not match observations")

    history_obs = np.empty((count, spec.history_obs_dim), dtype=np.float32)
    history_next_obs = np.empty_like(history_obs)
    past_states = deque(maxlen=spec.history_length)

    for index in range(count):
        starts_new_trajectory = index == 0
        if index > 0:
            starts_new_trajectory = bool(terminal[index - 1])
            if trajectory_ids is not None:
                starts_new_trajectory = starts_new_trajectory or (
                    trajectory_ids[index] != trajectory_ids[index - 1]
                )
        if starts_new_trajectory:
            past_states.clear()

        current = normalized_obs[index]
        next_observation = normalized_next_obs[index]
        past_states.append(current.copy())
        history_obs[index] = pack_observation_history(past_states, spec)

        next_states = deque(past_states, maxlen=spec.history_length)
        next_states.append(next_observation.copy())
        history_next_obs[index] = pack_observation_history(next_states, spec)

    return history_obs, history_next_obs


class OnlineObservationHistoryBuilder:
    def __init__(self, mean, std, spec):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.spec = spec
        self._states = deque(maxlen=spec.history_length)

    def reset(self, observation):
        self._states.clear()
        return self.append(observation)

    def append(self, observation):
        normalized = normalize_observations(observation, self.mean, self.std)
        if normalized.shape != (self.spec.raw_obs_dim,):
            raise ValueError(
                "Expected observation shape {}, got {}".format(
                    (self.spec.raw_obs_dim,), normalized.shape
                )
            )
        self._states.append(normalized.copy())
        return pack_observation_history(self._states, self.spec)
