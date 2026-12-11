"""Shared network building blocks and cellular topology constants."""

import math

import torch
from torch import nn
from torch.nn import functional as F


CELLS = 3
USERS = 50
RADIO = CELLS * USERS  # 150
ACTIONS = CELLS * (CELLS - 1)  # 6
OBS = RADIO + ACTIONS + RADIO  # 306
EPISODE_STEPS = 100
CIO_LOW = -6.0
CIO_HIGH = 6.0
DELTA_SCALE = 0.5
DEFAULT_HYSTERESIS = 3.0
LOG_SIG_MAX = 2.0
LOG_SIG_MIN = -20.0

EDGES = tuple((i, j) for i in range(CELLS) for j in range(CELLS) if i != j)
SOURCE_IDX, DEST_IDX = tuple(zip(*EDGES))
REVERSE_EDGES = tuple(EDGES.index((j, i)) for i, j in EDGES)


def user_matrix(values):
    """Reshape flattened (B, CELLS * USERS) BS-major values to (B, USERS, CELLS)."""
    return values.reshape(-1, CELLS, USERS).transpose(1, 2)


def user_radio_sequence(state):
    """Recover chronological per-user normalized RSRP sequence (B, USERS, H, CELLS)."""
    current = user_matrix(state[:, :RADIO]).contiguous()
    if state.shape[1] <= OBS:
        return current.unsqueeze(-2)
    frames = [current]
    for start in range(OBS, state.shape[1], RADIO):
        delta = user_matrix(state[:, start:start + RADIO]).contiguous()
        frames.append(frames[-1] - delta)
    frames.reverse()
    return torch.stack(frames, dim=-2).contiguous()


def radio_frames(state):
    """Extract current normalized RSRP and newest-first differences as (B, USERS, H * CELLS)."""
    frames = [user_matrix(state[:, :RADIO])]
    frames.extend(user_matrix(state[:, start:start + RADIO]) for start in range(OBS, state.shape[1], RADIO))
    return torch.cat(frames, dim=-1)


def radio_sequence(frames):
    """Recover chronological RSRP sequence (B, USERS, H, CELLS) from radio_frames."""
    blocks = frames.reshape(*frames.shape[:-1], -1, CELLS)
    current = blocks[..., :1, :]
    past = current - blocks[..., 1:, :].cumsum(dim=-2)
    return torch.cat((past.flip((-2,)), current), dim=-2)


def without_history(frames):
    """Replace past RSRP frames with the current frame by zeroing all history differences."""
    repeated = frames.clone()
    repeated[..., CELLS:] = 0.0
    return repeated


def updated_cio(raw, actions):
    """Apply incremental CIO action (in [-1, 1]) to normalized raw CIO observation."""
    width = CIO_HIGH - CIO_LOW
    cio = raw[..., RADIO:RADIO + ACTIONS] * width + CIO_LOW
    return (cio + DELTA_SCALE * actions).clamp(CIO_LOW, CIO_HIGH)


def connection_offsets(cio, serving, hysteresis):
    """Compute per-UE, per-BS A3 CIO + hysteresis offset matrix."""
    matrix = cio.new_zeros((*cio.shape[:-1], CELLS, CELLS))
    matrix[..., SOURCE_IDX, DEST_IDX] = cio
    return serving @ (matrix - matrix.transpose(-1, -2)) + hysteresis * serving


def squashed_sample(mean, log_std, num_samples=None):
    """Reparameterized tanh-squashed Gaussian sample and exact log-probability."""
    dist = torch.distributions.Normal(mean, log_std.exp())
    if num_samples is None:
        latent = dist.rsample()
        raw_logp = dist.log_prob(latent)
    else:
        raw_latent = dist.rsample((num_samples,))
        raw_logp = dist.log_prob(raw_latent).transpose(0, 1)
        latent = raw_latent.transpose(0, 1)
    log_det = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
    logp = (raw_logp - log_det).sum(dim=-1, keepdim=True)
    return latent.tanh(), logp


def squashed_log_prob(mean, log_std, action):
    """Evaluate log-probability of a logged action in (-1, 1) under a squashed Gaussian."""
    clipped = action.clamp(-0.999, 0.999)
    latent = 0.5 * (torch.log1p(clipped) - torch.log1p(-clipped))
    dist = torch.distributions.Normal(mean, log_std.exp())
    log_det = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
    return (dist.log_prob(latent) - log_det).sum(dim=-1, keepdim=True)


def flatten_grus(module):
    """Ensure compact cuDNN weights for all GRU submodules after deepcopy/device move."""
    for child in module.modules():
        if isinstance(child, nn.GRU):
            child.flatten_parameters()


class GaussianPolicyHead(nn.Module):
    """Two-layer ReLU MLP policy head outputting Gaussian mean and clipped log-std."""

    def __init__(self, in_dim, action_dim, hidden_size=256):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.mean_linear = nn.Linear(hidden_size, action_dim)
        self.log_std_linear = nn.Linear(hidden_size, action_dim)

    def forward(self, features):
        x = F.relu(self.l1(features))
        x = F.relu(self.l2(x))
        mean = self.mean_linear(x)
        log_std = torch.clamp(self.log_std_linear(x), LOG_SIG_MIN, LOG_SIG_MAX)
        return mean, log_std


class TwinMLP(nn.Module):
    """Twin two-layer ReLU Q-networks over concatenated (features, action)."""

    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        self.l1 = nn.Linear(obs_dim + action_dim, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.q1_output = nn.Linear(hidden_size, 1)

        self.l3 = nn.Linear(obs_dim + action_dim, hidden_size)
        self.l4 = nn.Linear(hidden_size, hidden_size)
        self.q2_output = nn.Linear(hidden_size, 1)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=1)
        q1 = self.q1_output(F.relu(self.l2(F.relu(self.l1(x)))))
        q2 = self.q2_output(F.relu(self.l4(F.relu(self.l3(x)))))
        return q1, q2


class UserAttentionEncoder(nn.Module):
    """Permutation-invariant UE set encoder with multi-head self-attention and mean/max pooling."""

    def __init__(self, obs_dim=OBS, action_dim=ACTIONS, embedding_dim=32, num_heads=4,
                 feedforward_dim=64, raw_cio=True):
        super().__init__()
        if int(embedding_dim) % int(num_heads) != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_base_stations = CELLS
        self.num_users = USERS
        self.embedding_dim = int(embedding_dim)

        user_input_dim = 2 * CELLS
        self.user_embedding = nn.Sequential(
            nn.Linear(user_input_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.user_attention = nn.MultiheadAttention(self.embedding_dim, int(num_heads), dropout=0.0)
        self.attention_norm = nn.LayerNorm(self.embedding_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(self.embedding_dim, int(feedforward_dim)),
            nn.ReLU(),
            nn.Linear(int(feedforward_dim), self.embedding_dim),
        )
        self.feedforward_norm = nn.LayerNorm(self.embedding_dim)
        self.cio_encoder = nn.Identity() if raw_cio else nn.Sequential(
            nn.Linear(self.action_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.output_dim = 2 * self.embedding_dim + (self.action_dim if raw_cio else self.embedding_dim)

    def split_user_tokens(self, observation):
        current = observation[:, :OBS]
        batch_size = current.shape[0]
        rsrp = current[:, :RADIO].reshape(batch_size, CELLS, USERS)
        association = current[:, RADIO + ACTIONS:OBS].reshape(batch_size, CELLS, USERS)
        user_tokens = torch.cat([rsrp, association], dim=1).transpose(1, 2).contiguous()
        cio = current[:, RADIO:RADIO + ACTIONS]
        return user_tokens, cio

    def forward(self, observation):
        user_tokens, cio = self.split_user_tokens(observation)
        sequence = self.user_embedding(user_tokens).transpose(0, 1)
        attended, _ = self.user_attention(sequence, sequence, sequence, need_weights=False)
        sequence = self.attention_norm(sequence + attended)
        sequence = self.feedforward_norm(sequence + self.feedforward(sequence)).transpose(0, 1)
        population_mean = sequence.mean(dim=1)
        population_max = sequence.max(dim=1).values
        cio_feature = self.cio_encoder(cio)
        return torch.cat([population_mean, population_max, cio_feature], dim=-1)


class LocalStateEncoder(UserAttentionEncoder):
    """Single-frame permutation-invariant UE set encoder with raw CIO concatenation."""

    def __init__(self):
        super().__init__(OBS, ACTIONS, raw_cio=True)


class LocalHistoryStateEncoder(UserAttentionEncoder):
    """Time-then-Set encoder: per-UE GRU over RSRP history followed by UE self-attention."""

    def __init__(self, gru_hidden_size=12):
        super().__init__(OBS, ACTIONS, raw_cio=True)
        self.gru_hidden_size = int(gru_hidden_size)
        self.radio_gru = nn.GRU(CELLS, self.gru_hidden_size, batch_first=True)
        base = self.user_embedding[0]
        self.user_embedding[0] = nn.Linear(base.in_features + self.gru_hidden_size, base.out_features)

    def split_user_tokens(self, observation):
        users, cio = super().split_user_tokens(observation[:, :OBS])
        sequence = user_radio_sequence(observation)
        _, hidden = self.radio_gru(sequence.flatten(0, 1).contiguous())
        history = hidden[0].unflatten(0, sequence.shape[:2])
        return torch.cat((users, history), dim=-1), cio


class StateActionCritic(nn.Module):
    """State-action critic with a history-aware set encoder."""

    def __init__(self):
        super().__init__()
        self.encoder = LocalHistoryStateEncoder()
        width = self.encoder.output_dim + CELLS + ACTIONS
        self.head = nn.Sequential(
            nn.Linear(width, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, loads, action):
        return self.head(torch.cat((self.encoder(state), loads, action), dim=1))

    def forward_from_encoded(self, encoded, loads, action):
        if action.ndim == 3:
            k = action.shape[1]
            enc_k = encoded.unsqueeze(1).expand(-1, k, -1)
            loads_k = loads.unsqueeze(1).expand(-1, k, -1)
            return self.head(torch.cat((enc_k, loads_k, action), dim=-1))
        return self.head(torch.cat((encoded, loads, action), dim=1))


class StateValueHead(nn.Module):
    """State value head with a history-aware set encoder."""

    def __init__(self):
        super().__init__()
        self.encoder = LocalHistoryStateEncoder()
        width = self.encoder.output_dim + CELLS
        self.head = nn.Sequential(
            nn.Linear(width, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, loads):
        return self.head(torch.cat((self.encoder(state), loads), dim=1))
