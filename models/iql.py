"""Implicit Q-Learning (IQL) model with optional permutation-invariant set encoder."""

import torch
from torch import nn

from models.components import (
    ACTIONS,
    CELLS,
    GaussianPolicyHead,
    StateActionCritic,
    StateValueHead,
    LocalHistoryStateEncoder,
)


class IQLModel(nn.Module):
    """IQL actor, twin Q critics, and state value network V(s)."""

    def __init__(self):
        super().__init__()
        self.local = LocalHistoryStateEncoder()
        self.actor = GaussianPolicyHead(self.local.output_dim + CELLS, ACTIONS)
        self.critics = nn.ModuleList(
            StateActionCritic() for _ in range(2)
        )
        self.value_net = StateValueHead()

    def policy(self, state, loads):
        return self.actor(torch.cat((self.local(state), loads), dim=1))

    def q_values(self, state, loads, action):
        return tuple(critic(state, loads, action) for critic in self.critics)

    def state_value(self, state, loads):
        return self.value_net(state, loads)

    @torch.no_grad()
    def act(self, state, loads):
        return self.policy(state, loads)[0].tanh()
