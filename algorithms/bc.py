"""Offline Behavioral Cloning (BC) training algorithm."""

import torch
from torch.nn import functional as F

from algorithms.common import make_actor_optimizer
from models.bc import BCModel
from models.components import flatten_grus


def train_bc(data, batches, args, on_progress, *, initial_state=None):
    """Train a behavioral cloning policy by MSE regression onto logged actions."""
    torch.manual_seed(args.seed)
    model = BCModel().to(batches.device)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    flatten_grus(model)

    optimizer = make_actor_optimizer(model.parameters(), args.actor_lr, args.actor_wd)
    initial_w = model.actor.mean_linear.weight.detach().clone()
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads, action = data["state"][rows], data["load"][rows], data["action"][rows]
        mean, _ = model.policy(state, loads)
        bc_loss = F.mse_loss(mean.tanh(), action)
        optimizer.zero_grad(set_to_none=True)
        bc_loss.backward()
        optimizer.step()

        if step == 10:
            audit = {"actor_updated": not torch.equal(initial_w, model.actor.mean_linear.weight.detach())}
            if not audit["actor_updated"]:
                raise RuntimeError(f"BC update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            on_progress(step, [float(bc_loss.detach())], model, audit, evaluate_now)
