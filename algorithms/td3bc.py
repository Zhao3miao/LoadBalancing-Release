"""Offline TD3+BC training algorithm."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.components import flatten_grus
from models.td3bc import TD3BCModel


def train_td3bc(data, batches, args, on_progress, *, initial_state=None):
    """Train offline TD3+BC (Fujimoto & Gu, NeurIPS 2021)."""
    torch.manual_seed(args.seed)
    model = TD3BCModel().to(batches.device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    target = deepcopy(model).eval().requires_grad_(False)
    flatten_grus(model)
    flatten_grus(target)

    q_pair = (model.critics[0].head[0].weight, model.critics[1].head[0].weight)
    if torch.equal(*q_pair):
        raise RuntimeError("Twin Q networks have identical initialization")
    initial_q = [w.detach().clone() for w in q_pair]
    initial_pi = model.actor.mean_linear.weight.detach().clone()

    q_opt = torch.optim.Adam(model.critics.parameters(), lr=args.critic_lr)
    pi_opt = make_actor_optimizer(
        list(model.local.parameters()) + list(model.actor.parameters()), args.actor_lr, args.actor_wd,
    )

    td3bc_alpha = float(args.td3bc_alpha)
    policy_noise = 0.2
    noise_clip = 0.5
    policy_freq = 2
    last_pi_loss = 0.0
    last_lmbda = 0.0
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads = data["state"][rows], data["load"][rows]
        action = data["action"][rows]
        next_state, next_loads = data["successor"][rows], data["next_load"][rows]
        reward, done = data["reward"][rows], data["done"][rows]

        # 1. Clipped double-Q TD3 update with target policy smoothing.
        with torch.no_grad():
            next_mean, _ = target.policy(next_state, next_loads)
            noise = (torch.randn_like(next_mean) * policy_noise).clamp(-noise_clip, noise_clip)
            next_action = (next_mean.tanh() + noise).clamp(-1.0, 1.0)
            next_q = torch.minimum(*target.q_values(next_state, next_loads, next_action))
            target_q = args.reward_scale * reward + args.gamma * (1.0 - done) * next_q
        q_loss = sum(F.mse_loss(q, target_q) for q in model.q_values(state, loads, action))
        q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_opt.step()

        # 2. Delayed deterministic TD3+BC policy update + Polyak sync.
        if step % policy_freq == 0:
            model.critics.requires_grad_(False)
            try:
                pi = model.policy(state, loads)[0].tanh()
                q_pi = model.critics[0](state, loads, pi)
                lmbda = td3bc_alpha / q_pi.abs().mean().detach().clamp_min(1e-4)
                pi_loss = -lmbda * q_pi.mean() + F.mse_loss(pi, action)
                pi_opt.zero_grad(set_to_none=True)
                pi_loss.backward()
                pi_opt.step()
                last_pi_loss = float(pi_loss.detach())
                last_lmbda = float(lmbda)
            finally:
                model.critics.requires_grad_(True)
            polyak_update((target,), (model,), tau=OFFLINE_TAU)

        if step == 10:
            audit = {
                "q1_updated": not torch.equal(initial_q[0], q_pair[0].detach()),
                "q2_updated": not torch.equal(initial_q[1], q_pair[1].detach()),
                "actor_updated": not torch.equal(initial_pi, model.actor.mean_linear.weight.detach()),
            }
            if not all(audit.values()):
                raise RuntimeError(f"TD3+BC update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            step_audit = dict(audit, td3bc_lambda=last_lmbda)
            on_progress(step, [float(q_loss.detach()), last_pi_loss], model, step_audit, evaluate_now)
