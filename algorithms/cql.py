"""Offline Conservative Q-Learning (CQL) training algorithm."""

from copy import deepcopy
import math

import torch
from torch.nn import functional as F

from algorithms.common import OFFLINE_TAU, make_actor_optimizer, polyak_update
from models.components import ACTIONS, flatten_grus, squashed_sample
from models.cql import CQLModel


def train_cql(data, batches, args, on_progress, *, initial_state=None):
    """Train offline CQL(H) (Kumar et al., NeurIPS 2020)."""
    torch.manual_seed(args.seed)
    model = CQLModel().to(batches.device)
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

    alpha = float(args.alpha) * float(args.reward_scale)
    cql_alpha = float(args.cql_alpha)
    num_samples = 10
    log_rand_density = ACTIONS * math.log(0.5)
    audit = {}

    for step, rows in enumerate(batches, 1):
        state, loads = data["state"][rows], data["load"][rows]
        action = data["action"][rows]
        next_state, next_loads = data["successor"][rows], data["next_load"][rows]
        reward, done = data["reward"][rows], data["done"][rows]

        # 1. Soft TD target + CQL(H) conservative OOD action penalty.
        with torch.no_grad():
            next_mean, next_log_std = model.policy(next_state, next_loads)
            next_action, next_logp = squashed_sample(next_mean, next_log_std)
            next_q = torch.minimum(*(c(next_state, next_loads, next_action) for c in target_critics)) - alpha * next_logp
            target_q = args.reward_scale * reward + args.gamma * (1.0 - done) * next_q

            curr_mean, curr_log_std = model.policy(state, loads)
            curr_a_k, curr_logp_k = squashed_sample(curr_mean, curr_log_std, num_samples=num_samples)
            next_a_k, next_logp_k = squashed_sample(next_mean, next_log_std, num_samples=num_samples)
            rand_a_k = torch.empty_like(curr_a_k).uniform_(-1.0, 1.0)

        td_loss = 0.0
        cql_loss = 0.0
        for critic in model.critics:
            enc_s = critic.encoder(state)
            enc_ns = critic.encoder(next_state)
            q_log = critic.forward_from_encoded(enc_s, loads, action)
            td_loss = td_loss + F.mse_loss(q_log, target_q)

            q_rand = critic.forward_from_encoded(enc_s, loads, rand_a_k) - log_rand_density
            q_curr = critic.forward_from_encoded(enc_s, loads, curr_a_k) - curr_logp_k
            q_next = critic.forward_from_encoded(enc_ns, next_loads, next_a_k) - next_logp_k
            cat_q = torch.cat((q_rand, q_curr, q_next), dim=1)
            cql_loss = cql_loss + (torch.logsumexp(cat_q, dim=1) - q_log).mean()

        total_q_loss = td_loss + cql_alpha * cql_loss
        q_opt.zero_grad(set_to_none=True)
        total_q_loss.backward()
        q_opt.step()

        # 2. SAC actor update against conservative twin Q.
        model.critics.requires_grad_(False)
        try:
            mean, log_std = model.policy(state, loads)
            sampled, logp = squashed_sample(mean, log_std)
            q_pi = torch.minimum(*model.q_values(state, loads, sampled))
            pi_loss = (alpha * logp - q_pi).mean()
            pi_opt.zero_grad(set_to_none=True)
            pi_loss.backward()
            pi_opt.step()
        finally:
            model.critics.requires_grad_(True)

        # 3. Polyak target update.
        polyak_update((target_critics,), (model.critics,), tau=OFFLINE_TAU)

        if step == 10:
            audit = {
                "q1_updated": not torch.equal(initial_q[0], q_pair[0].detach()),
                "q2_updated": not torch.equal(initial_q[1], q_pair[1].detach()),
                "actor_updated": not torch.equal(initial_pi, model.actor.mean_linear.weight.detach()),
            }
            if not all(audit.values()):
                raise RuntimeError(f"CQL update audit failed: {audit}")

        evaluate_now = step in args.evaluation_steps
        if step in (1, 10) or step % 100 == 0 or evaluate_now:
            step_audit = dict(audit, cql_penalty=float(cql_loss.detach()))
            losses = [float(td_loss.detach()), float(cql_loss.detach()), float(pi_loss.detach())]
            on_progress(step, losses, model, step_audit, evaluate_now)
