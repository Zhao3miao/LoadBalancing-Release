"""SAC model supporting flat MLP, shared-GRU, and permutation-invariant set encoders."""

import torch
from torch import nn

from models.components import (
    ACTIONS,
    CELLS,
    GaussianPolicyHead,
    LocalHistoryStateEncoder,
    OBS,
    RADIO,
    TwinMLP,
    user_radio_sequence,
)


class SACModel(nn.Module):
    """Offline SAC model selecting flat MLP, network-wide shared GRU, or per-UE set encoder."""

    def __init__(self, encoder="set"):
        super().__init__()
        if encoder not in ("mlp", "shared_gru", "set"):
            raise ValueError(f"Unsupported SAC encoder: {encoder!r}")
        self.encoder_type = encoder
        self.local = LocalHistoryStateEncoder() if encoder == "set" else None
        self.gru = nn.GRU(RADIO, 128, batch_first=True) if encoder == "shared_gru" else None

        width = (self.local.output_dim if self.local is not None else OBS) + CELLS
        if self.gru is not None:
            width += self.gru.hidden_size
        self.actor = GaussianPolicyHead(width, ACTIONS)
        self.critics = TwinMLP(width, ACTIONS)

    def features(self, state, loads, *, detach_history=False):
        if self.local is not None:
            encoded = self.local(state)
            if detach_history:
                encoded = encoded.detach()
            return torch.cat((encoded, loads), dim=1)
        parts = [state[:, :OBS], loads]
        if self.gru is not None:
            frames = user_radio_sequence(state).transpose(1, 2).flatten(2)
            _, hidden = self.gru(frames.contiguous())
            parts.append(hidden[0].detach() if detach_history else hidden[0])
        return torch.cat(parts, dim=1)

    def policy(self, state, loads):
        return self.actor(self.features(state, loads))

    def q_values(self, state, loads, action, *, detach_history=False):
        return self.critics(self.features(state, loads, detach_history=detach_history), action)

    @torch.no_grad()
    def act(self, state, loads):
        return self.policy(state, loads)[0].tanh()
