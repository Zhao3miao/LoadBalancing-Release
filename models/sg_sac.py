"""Self-contained model definitions for SG-SAC and its structural ablations."""

import torch
from torch import nn
from torch.nn import functional as F

from models.components import (
    ACTIONS,
    CELLS,
    DEFAULT_HYSTERESIS,
    DEST_IDX,
    EDGES,
    GaussianPolicyHead,
    LocalHistoryStateEncoder,
    LocalStateEncoder,
    OBS,
    RADIO,
    SOURCE_IDX,
    TwinMLP,
    USERS,
    connection_offsets,
    radio_frames,
    radio_sequence,
    updated_cio,
    user_matrix,
    without_history,
)


DEFAULT_MODULATION_DROPOUT = 0.25
MIN_ASSOCIATION_SCALE = 0.04


def cell_load_delta_features(load_head, probability, serving, loads, current, trend):
    """Build the shared network summary and six response features per directed link."""
    changes = load_head(probability, serving, loads, current, trend, link_effects=True)
    delta, source_delta_without, dest_delta_without = changes.split((CELLS, ACTIONS, ACTIONS), dim=1)
    next_load = loads + delta
    release = source_delta_without - delta[:, SOURCE_IDX]
    addition = delta[:, DEST_IDX] - dest_delta_without
    link_trend = trend[..., DEST_IDX] - trend[..., SOURCE_IDX]
    source_prob = probability[..., SOURCE_IDX]
    approach = (source_prob * link_trend.clamp_min(0.0)).mean(dim=1)
    signed = (source_prob * link_trend).mean(dim=1)
    links = torch.stack((next_load[:, SOURCE_IDX], next_load[:, DEST_IDX], release, addition, approach, signed), dim=-1)
    handover = (1.0 - (serving * probability).sum(dim=-1)).mean(dim=1, keepdim=True)
    summary = torch.cat((next_load.sort(dim=1).values, handover), dim=1)
    return summary, links, delta


def pair_radio_features(probabilities, trend, source, destination):
    """Per-UE directed-link features: [p_src, p_dst, delta_rsrp_dst - delta_rsrp_src]."""
    return torch.stack(
        (probabilities[..., source], probabilities[..., destination], trend[..., destination] - trend[..., source]),
        dim=-1,
    )


class UserRadioGRU(nn.Module):
    """Per-UE GRU encoding a finite chronological window of normalized RSRP frames."""

    def __init__(self, hidden_size=12):
        super().__init__()
        self.gru = nn.GRU(CELLS, hidden_size, batch_first=True)

    def forward(self, frames):
        sequence = radio_sequence(frames)
        _, hidden = self.gru(sequence.flatten(0, 1).contiguous())
        return hidden[0].unflatten(0, frames.shape[:2])


class RadioAssociationPredictor(nn.Module):
    """Shared exogenous RSRP forecaster + 3GPP A3 soft association response."""

    def __init__(self, hidden_size=12):
        super().__init__()
        self.radio = nn.Sequential(UserRadioGRU(hidden_size), nn.Linear(hidden_size, CELLS + 1))
        nn.init.zeros_(self.radio[-1].weight)
        nn.init.zeros_(self.radio[-1].bias)

    def radio_distribution(self, frames, current):
        change, log_scale = self.radio(frames).split((CELLS, 1), dim=-1)
        return current + change, MIN_ASSOCIATION_SCALE + F.softplus(log_scale)

    def forward(self, frames, current, offset):
        future, scale = self.radio_distribution(frames, current)
        scores = future + offset
        logits = (scores - scores.mean(dim=-1, keepdim=True)) / scale
        return logits, future


class FlatAssociationPredictor(RadioAssociationPredictor):
    """Ablation (--flat-assoc): replace the A3 formula with a flat association-matrix MLP."""

    def __init__(self, hidden_size=12):
        super().__init__(hidden_size=hidden_size)
        width = OBS + CELLS + RADIO + USERS + ACTIONS
        self.association = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, RADIO))

    def action_logits(self, frames, current, state, loads, cio):
        future, scale = self.radio_distribution(frames, current)
        forecast = future.flatten(1) / 100.0
        features = torch.cat((state[:, :OBS], loads, forecast, scale.log().flatten(1), cio / 6.0), dim=1)
        return self.association(features).unflatten(1, (USERS, CELLS)), future


class CellLoadDeltaHead(nn.Module):
    """Regress cell-load changes from differences in association-weighted UE features."""

    def __init__(self):
        super().__init__()
        self.user_encoder = nn.Sequential(nn.Linear(1, 4), nn.ReLU())
        self.cell_head = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, probability, serving, loads, current, trend, *, link_effects=False):
        signal = ((current + 90.0) / 20.0).unsqueeze(-1)
        before = self.user_encoder(signal)
        after = self.user_encoder(signal + trend.unsqueeze(-1) / 20.0)
        pooled = (probability.unsqueeze(-1) * after - serving.unsqueeze(-1) * before).mean(dim=-3)
        inputs = torch.cat((loads.unsqueeze(-1), pooled), dim=-1)
        if link_effects:
            mass = (serving[..., SOURCE_IDX] * probability[..., DEST_IDX]).unsqueeze(-1)
            restored = (mass * after[..., SOURCE_IDX, :]).mean(dim=-3)
            removed = (mass * after[..., DEST_IDX, :]).mean(dim=-3)
            source_without = torch.cat((loads[..., SOURCE_IDX, None], pooled[..., SOURCE_IDX, :] + restored), dim=-1)
            dest_without = torch.cat((loads[..., DEST_IDX, None], pooled[..., DEST_IDX, :] - removed), dim=-1)
            inputs = torch.cat((inputs, source_without, dest_without), dim=-2)
        return self.cell_head(inputs).squeeze(-1)


def association_response(predictor, raw, frames, action, loads, hysteresis, *, state=None, center=True):
    serving = user_matrix(raw[:, RADIO + ACTIONS:OBS])
    current = user_matrix(raw[:, :RADIO])
    cio = updated_cio(raw, action)
    if isinstance(predictor, FlatAssociationPredictor):
        logits, forecast = predictor.action_logits(frames, current, state, loads, cio)
    else:
        forecast, scale = predictor.radio_distribution(frames, current)
        scores = forecast + connection_offsets(cio, serving, hysteresis)
        if center:
            scores = scores - scores.mean(dim=-1, keepdim=True)
        logits = scores / scale
    return serving, current, logits, forecast


class MLPActor(nn.Module):
    """Pure-MLP actor matching MLP-SAC: 309 inputs -> 2x256 ReLU -> 6 Gaussian actions (no modulation)."""

    def __init__(self):
        super().__init__()
        self.action = GaussianPolicyHead(OBS + CELLS, ACTIONS)

    def forward(self, state, raw, frames, loads, predictor, load_head, hysteresis=DEFAULT_HYSTERESIS,
                *, drop_modulation=False):
        return self.action(torch.cat((state[:, :OBS], loads), dim=-1))


class DirectedLinkActor(nn.Module):
    """Propose a current-state action, then modulate it using its one-step response."""

    def __init__(self, *, flat=False, modulation_dropout=DEFAULT_MODULATION_DROPOUT):
        super().__init__()
        self.flat = flat
        self.modulation_dropout = modulation_dropout
        self.current = None if flat else LocalStateEncoder()
        self.link_users = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        if flat:
            # Match the structured actor's two stages in parameter count (88,512 vs 88,150; 23,086 vs 23,201).
            self.action = GaussianPolicyHead(OBS + CELLS, ACTIONS, hidden_size=177)
            self.modulation = nn.Sequential(
                nn.Linear(ACTIONS * 41, 68), nn.ReLU(), nn.Linear(68, 68), nn.ReLU(), nn.Linear(68, ACTIONS),
            )
        else:
            self.action = GaussianPolicyHead(self.current.output_dim + 3, 1, hidden_size=244)
            self.modulation = nn.Sequential(
                nn.Linear(37, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1),
            )
            # Preserve the established initialization of the original 37 input columns.
            layer = self.modulation[0]
            layer.weight = nn.Parameter(F.pad(layer.weight.detach(), (0, 4)))
            layer.in_features += 4
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        self.register_buffer("source", torch.tensor(SOURCE_IDX))
        self.register_buffer("destination", torch.tensor(DEST_IDX))

    def forward(self, state, raw, frames, loads, predictor, load_head, hysteresis=DEFAULT_HYSTERESIS,
                *, drop_modulation=False):
        if self.flat:
            mean, log_std = self.action(torch.cat((state[:, :OBS], loads), dim=-1))
        else:
            context = self.current(state[:, :OBS])[:, None].expand(-1, ACTIONS, -1)
            links = torch.stack((loads[:, self.source], loads[:, self.destination], state[:, RADIO:RADIO + ACTIONS]), dim=-1)
            mean, log_std = self.action(torch.cat((context, links), dim=-1))
            mean, log_std = mean.squeeze(-1), log_std.squeeze(-1)

        with torch.no_grad():
            base_action = mean.tanh()
            serving, current, logits, forecast = association_response(
                predictor, raw, frames, base_action, loads, hysteresis, state=state, center=False,
            )
            probability = logits.softmax(dim=-1)
            trend = forecast - current
            link_users = pair_radio_features(probability, trend, self.source, self.destination)
            _, link_response, load_delta = cell_load_delta_features(load_head, probability, serving, loads, current, trend)
            membership = serving[..., self.source]

        encoded = self.link_users(link_users)
        count = membership.sum(dim=1).unsqueeze(-1)
        pooled = (encoded * membership.unsqueeze(-1)).sum(dim=1) / count.clamp_min(1.0)
        endpoint_delta = torch.stack((load_delta[:, self.source], load_delta[:, self.destination]), dim=-1)
        inputs = torch.cat((base_action.unsqueeze(-1), pooled, endpoint_delta, link_response), dim=-1)
        modulation = self.modulation(inputs.flatten(1) if self.flat else inputs).reshape_as(mean)
        if drop_modulation and self.modulation_dropout > 0.0:
            keep = torch.rand(len(raw), 1, device=raw.device) >= self.modulation_dropout
            modulation = modulation * keep.to(modulation.dtype)
        return mean + modulation, log_std


class LoadTransferCritic(nn.Module):
    """BS-level cross-link value head reading predicted cell loads and marginal link transfers."""

    def __init__(self, summary_dim=4, link_dim=6):
        super().__init__()
        self.summary_dim = int(summary_dim)
        self.link_dim = int(link_dim)
        self.link_enc = nn.Sequential(nn.Linear(self.link_dim, 8), nn.LayerNorm(8), nn.ReLU())
        self.cell_enc = nn.Sequential(nn.Linear(16, 8), nn.LayerNorm(8), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(self.summary_dim + 8, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features):
        summary = features[:, :self.summary_dim]
        links = features[:, self.summary_dim:].unflatten(1, (ACTIONS, self.link_dim))
        e = self.link_enc(links)
        batch_size = e.shape[0]
        out_agg = e.new_zeros((batch_size, CELLS, 8))
        in_agg = e.new_zeros((batch_size, CELLS, 8))
        for k, (src, dst) in enumerate(EDGES):
            out_agg[:, src] = out_agg[:, src] + e[:, k]
            in_agg[:, dst] = in_agg[:, dst] + e[:, k]
        ctx = self.cell_enc(torch.cat((out_agg, in_agg), dim=-1)).mean(dim=1)
        return self.head(torch.cat((summary, ctx), dim=-1))


class SetCritic(nn.Module):
    """Set-SAC's history encoder and twin Q heads, independent of the actor."""

    def __init__(self):
        super().__init__()
        self.encoder = LocalHistoryStateEncoder()
        self.q_heads = TwinMLP(self.encoder.output_dim + CELLS, ACTIONS)

    def forward(self, state, loads, action):
        features = torch.cat((self.encoder(state), loads), dim=1)
        return self.q_heads(features, action)


class SGSACModel(nn.Module):
    """Complete SG-SAC module bundling shared predictor, cell-load head, twin critics, and actor."""

    def __init__(self, *, flat_actor=False, mlp_actor=False, flat_assoc=False, set_critic=False,
                 modulation_dropout=DEFAULT_MODULATION_DROPOUT, seed=None):
        super().__init__()
        if flat_actor and mlp_actor:
            raise ValueError("Cannot combine flat_actor and mlp_actor")
        self.flat_actor = bool(flat_actor)
        self.mlp_actor = bool(mlp_actor)
        self.flat_assoc = bool(flat_assoc)
        self.set_critic = bool(set_critic)

        if seed is not None:
            torch.manual_seed(seed)
        self.load_head = CellLoadDeltaHead()
        if seed is not None:
            torch.manual_seed(seed)
        self.predictor = FlatAssociationPredictor() if flat_assoc else RadioAssociationPredictor()
        if seed is not None:
            torch.manual_seed(seed)
        self.critics = nn.ModuleList(LoadTransferCritic() for _ in range(2))
        if self.mlp_actor:
            self.actor = MLPActor()
        else:
            self.actor = DirectedLinkActor(flat=flat_actor, modulation_dropout=modulation_dropout)
        if self.set_critic:
            # Keep the physical actor initialization and subsequent sampling stream aligned.
            with torch.random.fork_rng(devices=[]):
                self.critics = SetCritic()

    def predict_response(self, raw, frames, action, loads, hysteresis=DEFAULT_HYSTERESIS, *,
                         state=None, detach_load_inputs=False, include_critic_features=True):
        """Compute critic features, association logits, RSRP forecast, and predicted load deltas."""
        serving, current, logits, forecast = association_response(
            self.predictor, raw, frames, action, loads, hysteresis, state=state,
        )
        probability = logits.softmax(dim=-1)
        trend = forecast - current
        if detach_load_inputs:
            probability, trend = probability.detach(), trend.detach()
        if not include_critic_features:
            delta = self.load_head(probability, serving, loads, current, trend)
            return None, logits, forecast, delta
        summary, links, delta = cell_load_delta_features(self.load_head, probability, serving, loads, current, trend)
        return torch.cat((summary, links.flatten(1)), dim=1), logits, forecast, delta

    def q_values(self, features):
        return tuple(critic(features) for critic in self.critics)

    def action_values(self, state, raw, frames, loads, action, hysteresis):
        if self.set_critic:
            return self.critics(state, loads, action)
        features, _, _, _ = self.predict_response(
            raw, frames, action, loads, hysteresis, state=state if self.flat_assoc else None,
        )
        return self.q_values(features)

    def policy(self, state, raw, loads, hysteresis=DEFAULT_HYSTERESIS, *, repeat_current=False):
        frames = radio_frames(state)
        if repeat_current:
            frames = without_history(frames)
        return self.actor(state, raw, frames, loads, self.predictor, self.load_head, hysteresis)

    @torch.no_grad()
    def act(self, state, raw, loads, hysteresis=DEFAULT_HYSTERESIS, *, repeat_current=False):
        mean, _ = self.policy(state, raw, loads, hysteresis=hysteresis, repeat_current=repeat_current)
        return mean.tanh()
