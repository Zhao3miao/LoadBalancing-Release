"""TD3+BC model with optional permutation-invariant set encoder."""

import torch
from torch import nn

from models.components import ACTIONS, CELLS, GaussianPolicyHead, StateActionCritic, LocalHistoryStateEncoder


class TD3BCModel(nn.Module):
    """Deterministic actor (tanh mean) and twin critics for offline TD3+BC."""

    def __init__(self):
        super().__init__()
        self.local = LocalHistoryStateEncoder()
        self.actor = GaussianPolicyHead(self.local.output_dim + CELLS, ACTIONS)
        self.critics = nn.ModuleList(
            StateActionCritic() for _ in range(2)
        )

    def policy(self, state, loads):
        return self.actor(torch.cat((self.local(state), loads), dim=1))

    def q_values(self, state, loads, action):
        return tuple(critic(state, loads, action) for critic in self.critics)

    @torch.no_grad()
    def act(self, state, loads):
        return self.policy(state, loads)[0].tanh()
