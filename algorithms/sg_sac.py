"""Offline training algorithm for SG-SAC."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.components import REVERSE_EDGES, flatten_grus, squashed_sample
from models.sg_sac import DEFAULT_MODULATION_DROPOUT, SGSACModel


RSRP_LOSS_WEIGHT = 0.1


def connection_supervision(logits, future, logged_future, target):
    """Joint cross-entropy on next cell association + BS-centered SmoothL1 on next RSRP."""
    error = future - logged_future
    error = error - error.mean(dim=-1, keepdim=True)
    association_loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    prediction_loss = F.smooth_l1_loss(error, torch.zeros_like(error))
    return association_loss + RSRP_LOSS_WEIGHT * prediction_loss


def train_sg_sac(data, physics, batches, args, on_progress, *, initial_state=None):
    """Train SG-SAC or one of the paper ablations offline."""
    frames = physics["frames"]
    device = batches.device
    flat_actor = bool(getattr(args, "flat_actor", False))
    mlp_actor = bool(getattr(args, "mlp_actor", False))
    flat_assoc = bool(getattr(args, "flat_assoc", False))
    set_critic = bool(getattr(args, "set_critic", False))
    state = physics["history_state"] if set_critic else data["state"]

    model = SGSACModel(
        flat_actor=flat_actor, mlp_actor=mlp_actor, flat_assoc=flat_assoc, set_critic=set_critic, seed=args.seed,
        modulation_dropout=getattr(args, "modulation_dropout", DEFAULT_MODULATION_DROPOUT),
    ).to(device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    flatten_grus(model)

    physical_modules = (model.predictor, model.load_head)
    value_modules = (model.critics,) if set_critic else (*physical_modules, model.critics)
    if args.gamma > 0.0:
        target_model = deepcopy(model).eval().requires_grad_(False)
        flatten_grus(target_model)
        target_value_modules = (
            (target_model.critics,) if set_critic else
            (target_model.predictor, target_model.load_head, target_model.critics)
        )
    else:
        target_model = None
        target_value_modules = None

    actor_optimizer = make_actor_optimizer(model.actor.parameters(), args.actor_lr, args.actor_wd)
    critic_optimizer = torch.optim.Adam([
        {"params": model.predictor.parameters(), "lr": args.aux_lr},
        {"params": model.load_head.parameters(), "lr": args.aux_lr},
        {"params": model.critics.parameters(), "lr": args.critic_lr},
    ])

    alpha = float(args.alpha) * float(args.reward_scale)
    sym_penalty = float(args.sym_penalty)
    reverse_edges = torch.tensor(REVERSE_EDGES, device=device)
    for step, rows in enumerate(batches, 1):
        # 1. Soft TD target using the target critic and next action from the online actor.
        target_q = args.reward_scale * data["reward"][rows]
        if target_model is not None:
            with torch.no_grad():
                after = (rows + 1).remainder(len(frames))
                next_mean, next_log_std = model.actor(
                    state[after], data["raw"][after], frames[after], data["load"][after],
                    model.predictor, model.load_head, args.hysteresis,
                )
                next_action, next_logp = squashed_sample(next_mean, next_log_std)
                next_values = target_model.action_values(
                    state[after], data["raw"][after], frames[after], data["load"][after],
                    next_action, args.hysteresis,
                )
                next_value = torch.minimum(*next_values) - alpha * next_logp
                target_q = target_q + args.gamma * (1.0 - data["done"][rows]) * next_value

        # 2. Supervised predictor/load update and a separate TD update for the critic.
        batch_state, raw, radio, loads, action = (
            state[rows], data["raw"][rows], frames[rows], data["load"][rows], data["action"][rows],
        )
        features, logits, forecast, delta = model.predict_response(
            raw, radio, action, loads, args.hysteresis, state=batch_state,
            detach_load_inputs=True, include_critic_features=not set_critic,
        )
        if set_critic:
            values = model.critics(batch_state, loads, action)
        else:
            values = model.q_values(features.detach())
        value_loss = sum(F.mse_loss(q, target_q) for q in values)
        supervision_loss = connection_supervision(logits, forecast, physics["future"][rows], physics["target"][rows])
        load_loss = F.mse_loss(delta, data["next_load"][rows] - loads)

        critic_optimizer.zero_grad(set_to_none=True)
        (value_loss + supervision_loss + load_loss).backward()
        critic_optimizer.step()

        # 3. Reparameterized actor update through the frozen critic.
        mean, log_std = model.actor(
            batch_state, raw, radio, loads,
            model.predictor, model.load_head, args.hysteresis, drop_modulation=True,
        )
        sampled, logp = squashed_sample(mean, log_std)
        for mod in value_modules:
            mod.requires_grad_(False)
        try:
            policy_values = model.action_values(
                batch_state, raw, radio, loads, sampled, args.hysteresis,
            )
            policy_value = torch.minimum(*policy_values)
            actor_loss = (alpha * logp - policy_value).mean()
            if sym_penalty > 0.0:
                actor_loss = actor_loss + sym_penalty * (sampled + sampled[:, reverse_edges]).square().mean()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_optimizer.step()
        finally:
            for mod in value_modules:
                mod.requires_grad_(True)

        # 4. Polyak update of the modules used by the TD target.
        if target_value_modules is not None:
            polyak_update(target_value_modules, value_modules, tau=OFFLINE_TAU)

        evaluate_now = step in args.evaluation_steps
        if step == 1 or step % 100 == 0 or evaluate_now:
            losses = [float(x.detach()) for x in (value_loss, supervision_loss, load_loss, actor_loss)]
            if not np.isfinite(losses).all():
                raise ValueError(f"Nonfinite SG-SAC loss at step {step}: {losses}")
            on_progress(step, losses, model, {}, evaluate_now)
