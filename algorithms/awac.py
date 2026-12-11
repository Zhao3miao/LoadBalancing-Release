"""Offline Advantage-Weighted Actor-Critic (AWAC) training algorithm."""

from copy import deepcopy

import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.awac import AWACModel
from models.components import flatten_grus, squashed_log_prob, squashed_sample


def train_awac(data, batches, args, on_progress, *, initial_state=None):
    """Train offline AWAC (Nair et al., 2020) with advantage-weighted log-likelihood policy updates."""
    torch.manual_seed(args.seed)
    model = AWACModel().to(batches.device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    target_critics = deepcopy(model.critics).eval().requires_grad_(False)
    flatten_grus(model)
    flatten_grus(target_critics)

    q_pair = (model.critics[0].head[0].weight, model.critics[1].head[0].weight)
    if torch.equal(*q_pair):
        raise RuntimeError("Twin Q networks have identical initialization")
    initial_q = [w.detach().clone() for w in q_pair]
    initial_pi = model.actor.mean_linear.weight.detach().clone()

    q_opt = torch.optim.Adam(model.critics.parameters(), lr=args.critic_lr)
    pi_opt = make_actor_optimizer(
        list(model.local.parameters()) + list(model.actor.parameters()), args.actor_lr, args.actor_wd,
    )

    awac_lambda = float(args.awac_lambda)
    max_weight = 20.0
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads = data["state"][rows], data["load"][rows]
        action = data["action"][rows]
        next_state, next_loads = data["successor"][rows], data["next_load"][rows]
        reward, done = data["reward"][rows], data["done"][rows]

        # 1. Twin Q TD update with in-policy sampled next actions.
        with torch.no_grad():
            next_mean, next_log_std = model.policy(next_state, next_loads)
            next_action, _ = squashed_sample(next_mean, next_log_std)
            next_q = torch.minimum(*(c(next_state, next_loads, next_action) for c in target_critics))
            target_q = args.reward_scale * reward + args.gamma * (1.0 - done) * next_q
        q_loss = sum(F.mse_loss(q, target_q) for q in model.q_values(state, loads, action))
        q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        q_opt.step()

        # 2. Advantage-weighted maximum-likelihood actor update on logged actions.
        mean, log_std = model.policy(state, loads)
        with torch.no_grad():
            pi_action, _ = squashed_sample(mean, log_std)
            v_pi = torch.minimum(*(c(state, loads, pi_action) for c in target_critics))
            q_log = torch.minimum(*(c(state, loads, action) for c in target_critics))
            adv = q_log - v_pi
            weights = torch.exp((adv / awac_lambda).clamp(max=10.0)).clamp(max=max_weight)
        logp = squashed_log_prob(mean, log_std, action)
        pi_loss = -(weights * logp).mean()
        pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_opt.step()

        # 3. Polyak target update.
        polyak_update((target_critics,), (model.critics,), tau=OFFLINE_TAU)

        if step == 10:
            audit = {
                "q1_updated": not torch.equal(initial_q[0], q_pair[0].detach()),
                "q2_updated": not torch.equal(initial_q[1], q_pair[1].detach()),
                "actor_updated": not torch.equal(initial_pi, model.actor.mean_linear.weight.detach()),
            }
            if not all(audit.values()):
                raise RuntimeError(f"AWAC update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            step_audit = dict(
                audit,
                awac_w_mean=float(weights.mean()),
                awac_w_max=float(weights.max()),
                adv_std=float(adv.std(unbiased=False)),
            )
            on_progress(step, [float(q_loss.detach()), float(pi_loss.detach())], model, step_audit, evaluate_now)
