"""Offline Soft Actor-Critic (SAC) training for MLP-SAC, Shared-GRU-SAC, and Set-SAC."""

from copy import deepcopy
from itertools import chain

import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.components import flatten_grus, squashed_sample
from models.sac import SACModel


def train_sac(data, batches, args, on_progress, *, initial_state=None):
    """Train offline SAC with flat MLP, shared GRU, or permutation-invariant set encoder."""
    encoder_map = {
        "mlp_sac": "mlp",
        "shared_gru_sac": "shared_gru",
        "set_sac": "set",
    }
    encoder = encoder_map[args.method]

    torch.manual_seed(args.seed)
    model = SACModel(encoder=encoder).to(batches.device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    target = deepcopy(model).eval().requires_grad_(False)
    flatten_grus(model)
    flatten_grus(target)

    # Shared encoder receives both critic and actor gradients in one actor-optimizer step.
    actor_modules = [mod for mod in (model.actor, model.local, model.gru) if mod is not None]
    actor_params = chain.from_iterable(mod.parameters() for mod in actor_modules)
    actor_optimizer = make_actor_optimizer(actor_params, args.actor_lr, args.actor_wd)
    critic_optimizer = torch.optim.Adam(model.critics.parameters(), lr=args.critic_lr)

    q_pair = (model.critics.l1.weight, model.critics.l3.weight)
    if torch.equal(*q_pair):
        raise RuntimeError("Twin Q networks have identical initialization")
    initial_q = [w.detach().clone() for w in q_pair]

    alpha = float(args.alpha) * float(args.reward_scale)
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads = data["state"][rows], data["load"][rows]
        action = data["action"][rows]
        next_state, next_loads = data["successor"][rows], data["next_load"][rows]
        reward, done = data["reward"][rows], data["done"][rows]

        with torch.no_grad():
            next_action, next_logp = squashed_sample(*model.policy(next_state, next_loads))
            next_value = torch.minimum(*target.q_values(next_state, next_loads, next_action)) - alpha * next_logp
            target_q = args.reward_scale * reward + args.gamma * (1.0 - done) * next_value

        q_loss = sum(F.mse_loss(q, target_q) for q in model.q_values(state, loads, action))
        actor_optimizer.zero_grad(set_to_none=True)
        critic_optimizer.zero_grad(set_to_none=True)
        q_loss.backward()
        critic_optimizer.step()

        model.critics.requires_grad_(False)
        try:
            sampled, logp = squashed_sample(*model.policy(state, loads))
            value = torch.minimum(*model.q_values(state, loads, sampled, detach_history=True))
            actor_loss = (alpha * logp - value).mean()
            actor_loss.backward()
        finally:
            model.critics.requires_grad_(True)
        actor_optimizer.step()

        polyak_update((target,), (model,), tau=OFFLINE_TAU)

        if step == 10:
            audit = {
                f"q{i}_updated": not torch.equal(before, after.detach())
                for i, (before, after) in enumerate(zip(initial_q, q_pair), 1)
            }
            if not all(audit.values()):
                raise RuntimeError(f"Twin Q update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            on_progress(step, [float(q_loss.detach()), float(actor_loss.detach())], model, audit, evaluate_now)
