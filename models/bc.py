"""Behavioral Cloning (BC) model with optional permutation-invariant set encoder."""

import torch
from torch import nn

from models.components import ACTIONS, CELLS, GaussianPolicyHead, LocalHistoryStateEncoder


class BCModel(nn.Module):
    """Gaussian policy trained by supervised behavioral cloning."""

    def __init__(self):
        super().__init__()
        self.local = LocalHistoryStateEncoder()
        self.actor = GaussianPolicyHead(self.local.output_dim + CELLS, ACTIONS)

    def policy(self, state, loads):
        return self.actor(torch.cat((self.local(state), loads), dim=1))

    @torch.no_grad()
    def act(self, state, loads):
        return self.policy(state, loads)[0].tanh()
