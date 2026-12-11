"""Offline Implicit Q-Learning (IQL) training algorithm."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.components import flatten_grus
from models.iql import IQLModel


def train_iql(data, batches, args, on_progress, *, initial_state=None):
    """Train offline IQL (Kostrikov et al., ICLR 2022) with expectile V and AWR policy extraction."""
    torch.manual_seed(args.seed)
    model = IQLModel().to(batches.device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    target_critics = deepcopy(model.critics).eval().requires_grad_(False)
    flatten_grus(model)
    flatten_grus(target_critics)

    q_pair = (model.critics[0].head[0].weight, model.critics[1].head[0].weight)
    if torch.equal(*q_pair):
        raise RuntimeError("Twin Q networks have identical initialization")
    initial_q = [w.detach().clone() for w in q_pair]
    initial_v = model.value_net.head[0].weight.detach().clone()
    initial_pi = model.actor.mean_linear.weight.detach().clone()

    v_opt = torch.optim.Adam(model.value_net.parameters(), lr=args.critic_lr)
    q_opt = torch.optim.Adam(model.critics.parameters(), lr=args.critic_lr)
    pi_opt = make_actor_optimizer(
        list(model.local.parameters()) + list(model.actor.parameters()), args.actor_lr, args.actor_wd,
    )

    expectile = float(args.iql_expectile)
    beta = float(args.iql_beta)
    max_weight = 100.0
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads = data["state"][rows], data["load"][rows]
        action = data["action"][rows]
        next_state, next_loads = data["successor"][rows], data["next_load"][rows]
        reward, done = data["reward"][rows], data["done"][rows]

        # 1. Expectile regression for V(s) on logged actions only.
        with torch.no_grad():
            q_tgt = torch.minimum(*(c(state, loads, action) for c in target_critics))
        v = model.state_value(state, loads)
        diff = q_tgt - v
        expectile_w = torch.where(diff > 0, expectile, 1.0 - expectile)
        v_loss = (expectile_w * diff.square()).mean()
        v_opt.zero_grad(set_to_none=True)
        v_loss.backward()
        v_opt.step()

        # 2. Twin Q regression toward r + gamma * (1 - done) * V(s').
        with torch.no_grad():
            next_v = model.state_value(next_state, next_loads)
            target_q = args.reward_scale * reward + args.gamma * (1.0 - done) * next_v
        q_loss = sum(F.mse_loss(q, target_q) for q in model.q_values(state, loads, action))
        q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_opt.step()

        # 3. Advantage-weighted regression (AWR) policy extraction.
        with torch.no_grad():
            adv = q_tgt - v.detach()
            weights = torch.exp(beta * adv).clamp(max=max_weight)
        mean, _ = model.policy(state, loads)
        per_sample_mse = (mean.tanh() - action).square().mean(dim=-1, keepdim=True)
        pi_loss = (weights * per_sample_mse).mean()
        pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_opt.step()

        # 4. Polyak target update.
        polyak_update((target_critics,), (model.critics,), tau=OFFLINE_TAU)

        if step == 10:
            audit = {
                "q1_updated": not torch.equal(initial_q[0], q_pair[0].detach()),
                "q2_updated": not torch.equal(initial_q[1], q_pair[1].detach()),
                "v_updated": not torch.equal(initial_v, model.value_net.head[0].weight.detach()),
                "actor_updated": not torch.equal(initial_pi, model.actor.mean_linear.weight.detach()),
            }
            if not all(audit.values()):
                raise RuntimeError(f"IQL update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            step_audit = dict(
                audit,
                awr_w_mean=float(weights.mean()),
                awr_w_std=float(weights.std(unbiased=False)),
                awr_w_max=float(weights.max()),
                adv_std=float(adv.std(unbiased=False)),
            )
            losses = [float(v_loss.detach()), float(q_loss.detach()), float(pi_loss.detach())]
            on_progress(step, losses, model, step_audit, evaluate_now)
