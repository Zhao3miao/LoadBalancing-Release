"""Closed-loop evaluation on held-out target scenarios (C, D, E)."""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from common.mdp_config import apply_mdp_overrides
from data.dataset import TARGET_FAMILIES, normalize_obs
from env.cio_load_balancing_env import CIOLoadBalancingEnv as SyntheticEnv
from env.cio_load_balancing_env_real import CIOLoadBalancingEnv as RealEnv
from models.components import ACTIONS, DEFAULT_HYSTERESIS, EPISODE_STEPS, RADIO, user_matrix
from models.sg_sac import SGSACModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _env_class(env_name):
    if env_name == "real":
        return RealEnv
    if env_name in ("synthetic", "synthetic_gm"):
        return SyntheticEnv
    raise ValueError(f"Unsupported env_name: {env_name!r}")


def load_eval_cases(
    env_name,
    *,
    scenario_root=None,
    test_configs_per_scene=10,
    total_prbs=50,
    user_demand_bps=2000000.0,
    reward_type="structured_mlb",
    load_weight=1.0,
    shortfall_weight=None,
    handover_weight=1.0,
):
    """Load the held-out Target C/D/E YAML configurations with MDP overrides applied."""
    environment = "synthetic_gm" if env_name == "synthetic" else env_name
    root = Path(scenario_root) if scenario_root is not None else PROJECT_ROOT / "scenarios/target" / environment
    mdp_args = argparse.Namespace(
        total_prbs=total_prbs,
        user_demand_bps=user_demand_bps,
        reward_type=reward_type,
        load_weight=load_weight,
        shortfall_weight=shortfall_weight,
        handover_weight=handover_weight,
    )
    cases = []
    for scene in TARGET_FAMILIES:
        files = sorted((root / scene).glob("*.yaml"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if [int(p.stem.rsplit("_", 1)[1]) for p in files] != list(range(10)):
            raise ValueError(f"Expected configurations 0..9 in {root / scene}")
        for path in files[:test_configs_per_scene]:
            config = yaml.load(path.read_bytes(), Loader=YAML_LOADER)
            cases.append((scene, path.name, apply_mdp_overrides(config, mdp_args)))
    return cases


def evaluate_actions(action_fn, cases, env_name, *, mean=None, std=None, history=5, include_p10=False,
                     on_frame=None):
    """Evaluate closed-loop episodes and optionally observe each environment frame."""
    metric_names = ("load_std", "handover_rate", "throughput_mbps", "demand_satisfaction_rate", "overload_ratio")
    if include_p10:
        metric_names += ("p10_user_rate_mbps",)
    env_cls = _env_class(env_name)
    envs = [env_cls(deepcopy(cfg)) for _, _, cfg in cases]
    raw = np.stack([env.reset()[0] for env in envs])
    if on_frame is not None:
        for env in envs:
            on_frame(env, 0)
    load = np.array([[b["resource_utilization"] for b in env.base_stations] for env in envs], dtype=np.float32)
    previous = normalize_obs(raw, mean, std)[:, :RADIO]
    differences = np.zeros((len(cases), (history - 1) * RADIO), dtype=np.float32)

    costs = np.zeros(len(cases), dtype=np.float64)
    totals = np.zeros((len(cases), len(metric_names)), dtype=np.float64)

    for tick in range(EPISODE_STEPS):
        norm = normalize_obs(raw, mean, std)
        delta = norm[:, :RADIO] - previous
        if history > 1:
            differences = np.concatenate((delta, differences[:, :-RADIO]), axis=1)
        trajectory = np.concatenate((norm, differences), axis=1)
        action = action_fn(trajectory, raw, load)
        if action.shape != (len(cases), ACTIONS):
            raise ValueError(f"Unexpected action shape: {action.shape}")
        if not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite evaluation action")

        transitions = [env.step(act) for env, act in zip(envs, action)]
        if any(bool(v[2] or v[3]) != (tick == EPISODE_STEPS - 1) for v in transitions):
            raise ValueError("Unexpected episode horizon during evaluation")

        previous = norm[:, :RADIO]
        raw = np.stack([v[0] for v in transitions])
        load = np.stack([v[4]["offered_loads"] for v in transitions]).astype(np.float32)
        costs += -np.array([v[1] for v in transitions], dtype=np.float64)

        for idx, (env, tr) in enumerate(zip(envs, transitions)):
            info = tr[4]
            offered = np.asarray(info["required_prbs"], dtype=np.float64) / info["total_prbs"]
            demand = env._user_demand_bps()
            satisfied = sum(
                u.get("connected_bs") is not None and u.get("achieved_rate", 0.0) >= demand - 1e-6
                for u in env.mobile_devices
            )
            users = max(1, env.num_devices)
            totals[idx, :5] += (
                offered.std(),
                info["handover_count"] / users,
                info["throughput"] / 1e6,
                satisfied / users,
                (offered > 1.0).mean(),
            )
            if include_p10:
                rates = [u.get("achieved_rate", 0.0) if u.get("connected_bs") is not None else 0.0
                         for u in env.mobile_devices]
                totals[idx, 5] += np.quantile(rates, 0.10) / 1e6
            if on_frame is not None:
                on_frame(env, tick + 1)

    episodes = [dict(scene=s, config=f, cost=float(c)) for (s, f, _), c in zip(cases, costs)]
    result = dict(mean_cost=float(costs.mean()), episodes=episodes)
    means = totals / EPISODE_STEPS
    for name, values in zip(metric_names, means.T):
        result[f"mean_{name}"] = float(values.mean())
        for episode, value in zip(result["episodes"], values):
            episode[name] = float(value)
    return result


@torch.no_grad()
def evaluate_model(model, cases, env_name, mean, std, device, *, history=5, hysteresis=DEFAULT_HYSTERESIS,
                   repeat_current=False, include_p10=False, on_frame=None):
    """Evaluate any refactored model on the given cases."""
    was_training = model.training
    model.eval()
    try:
        if isinstance(model, SGSACModel):
            def action_fn(trajectory, raw, load):
                t_state = torch.as_tensor(trajectory, device=device)
                t_raw = torch.as_tensor(raw, device=device)
                t_load = torch.as_tensor(load, device=device)
                return model.act(t_state, t_raw, t_load, hysteresis=hysteresis, repeat_current=repeat_current).cpu().numpy()
        else:
            def action_fn(trajectory, raw, load):
                t_state = torch.as_tensor(trajectory, device=device)
                t_load = torch.as_tensor(load, device=device)
                return model.act(t_state, t_load).cpu().numpy()
        return evaluate_actions(action_fn, cases, env_name, mean=mean, std=std, history=history,
                                include_p10=include_p10, on_frame=on_frame)
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def evaluate_rsrp_substitution(model, cases, env_name, mean, std, device, *, history, true_next):
    """Replace only the forecast RSRP, preserving the learned association temperature."""
    traces = []
    for _, _, config in cases:
        env = _env_class(env_name)(deepcopy(config))
        state, _ = env.reset()
        trace = [state[:RADIO].copy()]
        zero = np.zeros(ACTIONS, dtype=np.float32)
        for _ in range(EPISODE_STEPS):
            state, _, _, _, _ = env.step(zero)
            trace.append(state[:RADIO].copy())
        traces.append(trace)
    traces = np.asarray(traces).transpose(1, 0, 2)
    future = user_matrix(torch.as_tensor(traces[1:].reshape(-1, RADIO), device=device))
    future = future.unflatten(0, (EPISODE_STEPS, len(cases)))
    original = model.predictor.radio_distribution
    tick = 0

    def distribution(frames, current):
        _, scale = original(frames, current)
        return (future[tick] if true_next else current), scale

    def policy(trajectory, raw, load):
        nonlocal tick
        np.testing.assert_array_equal(raw[:, :RADIO], traces[tick])
        tensors = (torch.as_tensor(value, device=device) for value in (trajectory, raw, load))
        action = model.act(*tensors)
        tick += 1
        return action.cpu().numpy()

    with patch.object(model.predictor, "radio_distribution", side_effect=distribution):
        return evaluate_actions(policy, cases, env_name, mean=mean, std=std, history=history)
