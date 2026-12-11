"""Shared offline RL training constants and optimizer helpers."""

import torch


OFFLINE_ACTOR_LR = 3e-5
OFFLINE_ACTOR_WD = 1e-3
OFFLINE_CRITIC_LR = 1e-3
OFFLINE_AUX_LR = 2e-3
OFFLINE_GAMMA = 0.95
OFFLINE_TAU = 0.02
OFFLINE_ENTROPY_ALPHA = 0.002
OFFLINE_REWARD_SCALE = 1.0
OFFLINE_BATCH_SIZE = 256
OFFLINE_TRAIN_STEPS = 10000
OFFLINE_EVAL_INTERVAL = 2000
OFFLINE_SYM_PENALTY = 0.05


def make_actor_optimizer(parameters, lr, weight_decay):
    if weight_decay == 0.0:
        return torch.optim.Adam(parameters, lr=lr)
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def polyak_update(target_modules, online_modules, tau=OFFLINE_TAU):
    for target_mod, online_mod in zip(target_modules, online_modules):
        for slow, fast in zip(target_mod.parameters(), online_mod.parameters()):
            slow.lerp_(fast, tau)
