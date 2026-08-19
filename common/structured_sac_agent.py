from copy import deepcopy

import numpy as np
import parl
from parl.algorithms import SAC
from parl.utils import ReplayMemory
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.mobility_history import mobility_history_observation_dim
from common.offline_datasets import structured_observation_slices


REPRESENTATION_VARIANTS = ("full", "local_only", "global_only")
LOG_SIG_MAX = 2.0
LOG_SIG_MIN = -20.0


def directed_link_indices(num_base_stations):
    """Return the environment's source-major directed CIO link order."""
    sources = []
    targets = []
    for source in range(int(num_base_stations)):
        for target in range(int(num_base_stations)):
            if source != target:
                sources.append(source)
                targets.append(target)
    return sources, targets


def _structured_dimensions(base_obs_dim, action_dim):
    slices = structured_observation_slices(base_obs_dim, action_dim)
    num_base_stations = int(
        round((1.0 + (1.0 + 4.0 * int(action_dim)) ** 0.5) / 2.0)
    )
    rsrp_dim = slices["rsrp"].stop - slices["rsrp"].start
    num_users = rsrp_dim // num_base_stations
    return slices, num_base_stations, num_users


def _make_gate(input_dim, hidden_dim):
    gate = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, 1),
        nn.Sigmoid(),
    )
    nn.init.constant_(gate[2].bias, 0.0)
    return gate


class UserAttentionStateEncoder(nn.Module):
    def __init__(
        self,
        obs_dim,
        action_dim,
        embedding_dim=32,
        num_heads=4,
        feedforward_dim=64,
    ):
        super().__init__()
        if int(embedding_dim) % int(num_heads) != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        slices, num_base_stations, num_users = _structured_dimensions(
            obs_dim, action_dim
        )
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_base_stations = int(num_base_stations)
        self.num_users = int(num_users)
        self.rsrp_start = int(slices["rsrp"].start)
        self.rsrp_stop = int(slices["rsrp"].stop)
        self.cio_start = int(slices["cio"].start)
        self.cio_stop = int(slices["cio"].stop)
        self.association_start = int(slices["association"].start)
        self.association_stop = int(slices["association"].stop)
        self.embedding_dim = int(embedding_dim)

        user_input_dim = 2 * self.num_base_stations
        self.user_embedding = nn.Sequential(
            nn.Linear(user_input_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.user_attention = nn.MultiheadAttention(
            self.embedding_dim, int(num_heads), dropout=0.0
        )
        self.attention_norm = nn.LayerNorm(self.embedding_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(self.embedding_dim, int(feedforward_dim)),
            nn.ReLU(),
            nn.Linear(int(feedforward_dim), self.embedding_dim),
        )
        self.feedforward_norm = nn.LayerNorm(self.embedding_dim)
        self.cio_encoder = nn.Sequential(
            nn.Linear(self.action_dim, self.embedding_dim),
            nn.ReLU(),
        )
        self.output_dim = 3 * self.embedding_dim

    def split_user_tokens(self, observation):
        if observation.ndim != 2 or observation.shape[1] != self.obs_dim:
            raise ValueError(
                "Expected observation shape [B, {}], got {}".format(
                    self.obs_dim, tuple(observation.shape)
                )
            )
        batch_size = observation.shape[0]
        rsrp = observation[:, self.rsrp_start : self.rsrp_stop].reshape(
            batch_size, self.num_base_stations, self.num_users
        )
        association = observation[
            :, self.association_start : self.association_stop
        ].reshape(batch_size, self.num_base_stations, self.num_users)
        user_tokens = torch.cat([rsrp, association], dim=1).transpose(1, 2)
        cio = observation[:, self.cio_start : self.cio_stop]
        return user_tokens.contiguous(), cio

    def forward(self, observation):
        user_tokens, cio = self.split_user_tokens(observation)
        sequence = self.user_embedding(user_tokens).transpose(0, 1)
        attended, _ = self.user_attention(
            sequence, sequence, sequence, need_weights=False
        )
        sequence = self.attention_norm(sequence + attended)
        sequence = self.feedforward_norm(
            sequence + self.feedforward(sequence)
        ).transpose(0, 1)
        population_mean = sequence.mean(dim=1)
        population_max = sequence.max(dim=1).values
        cio_feature = self.cio_encoder(cio)
        return torch.cat(
            [population_mean, population_max, cio_feature], dim=-1
        )


class AuxiliaryRegularizedSAC(SAC):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_diagnostics = {}

    @staticmethod
    def _defer_diagnostics(diagnostics):
        return {
            key: value.detach() if torch.is_tensor(value) else value
            for key, value in diagnostics.items()
        }

    def _critic_learn(self, obs, action, reward, next_obs, terminal):
        with torch.no_grad():
            next_action, next_log_pro = self.sample(next_obs)
            q1_next, q2_next = self.target_model.value(next_obs, next_action)
            target_q = torch.min(q1_next, q2_next) - self.alpha * next_log_pro
            target_q = reward + self.gamma * (1.0 - terminal) * target_q
        current_q1, current_q2 = self.model.value(obs, action)
        sac_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(
            current_q2, target_q
        )
        auxiliary_loss, diagnostics = self.model.critic_auxiliary_loss(obs)
        critic_loss = sac_loss + auxiliary_loss

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.latest_diagnostics.update(
            {
                "critic_sac_loss": sac_loss.detach(),
                "critic_total_loss": critic_loss.detach(),
            }
        )
        self.latest_diagnostics.update(self._defer_diagnostics(diagnostics))
        return critic_loss

    def _actor_learn(self, obs):
        action, log_probability = self.sample(obs)
        q1_pi, q2_pi = self.model.value(obs, action)
        sac_loss = (
            self.alpha * log_probability - torch.min(q1_pi, q2_pi)
        ).mean()
        auxiliary_loss, diagnostics = self.model.actor_auxiliary_loss(obs)
        actor_loss = sac_loss + auxiliary_loss

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.latest_diagnostics.update(
            {
                "actor_sac_loss": sac_loss.detach(),
                "actor_total_loss": actor_loss.detach(),
            }
        )
        self.latest_diagnostics.update(self._defer_diagnostics(diagnostics))
        return actor_loss


class LocalAugmentedQ(parl.Model):
    def __init__(
        self,
        base_obs_dim,
        action_dim,
        hidden_size=256,
        embedding_dim=32,
        num_heads=4,
        feedforward_dim=64,
        **unused_kwargs,
    ):
        super().__init__()
        self.base_obs_dim = int(base_obs_dim)
        self.local_encoder = UserAttentionStateEncoder(
            base_obs_dim,
            action_dim,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(
                self.local_encoder.output_dim + int(action_dim),
                int(hidden_size),
            ),
            nn.ReLU(),
            nn.Linear(int(hidden_size), int(hidden_size)),
            nn.ReLU(),
            nn.Linear(int(hidden_size), 1),
        )

    def forward(self, augmented_observation, action):
        current = augmented_observation[:, : self.base_obs_dim]
        state_feature = self.local_encoder(current)
        return self.head(torch.cat([state_feature, action], dim=-1))


class GlobalTrajectoryQueryEncoder(nn.Module):
    def __init__(
        self,
        augmented_obs_dim,
        base_obs_dim,
        action_dim,
        history_len=8,
        embedding_dim=32,
        num_heads=4,
        feedforward_dim=64,
        user_keep_probability=0.7,
        noise_std=0.02,
    ):
        super().__init__()
        if int(embedding_dim) % int(num_heads) != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        slices, num_base_stations, num_users = _structured_dimensions(
            base_obs_dim, action_dim
        )
        self.augmented_obs_dim = int(augmented_obs_dim)
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        self.history_len = int(history_len)
        self.num_deltas = self.history_len - 1
        self.embedding_dim = int(embedding_dim)
        self.num_base_stations = int(num_base_stations)
        self.num_users = int(num_users)
        self.rsrp_start = int(slices["rsrp"].start)
        self.rsrp_stop = int(slices["rsrp"].stop)
        self.rsrp_dim = self.rsrp_stop - self.rsrp_start
        self.association_start = int(slices["association"].start)
        self.association_stop = int(slices["association"].stop)
        self.user_keep_probability = float(user_keep_probability)
        self.noise_std = float(noise_std)
        if not 0.0 < self.user_keep_probability <= 1.0:
            raise ValueError("user_keep_probability must be in (0, 1]")
        if self.noise_std < 0.0:
            raise ValueError("noise_std must be non-negative")

        sources, targets = directed_link_indices(self.num_base_stations)
        if len(sources) != self.action_dim:
            raise ValueError("action_dim does not match directed CIO links")
        self.register_buffer(
            "source_indices", torch.tensor(sources, dtype=torch.long)
        )
        self.register_buffer(
            "target_indices", torch.tensor(targets, dtype=torch.long)
        )

        self.temporal_input = nn.Sequential(
            nn.Linear(self.num_base_stations, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim),
        )
        self.temporal_gru = nn.GRU(
            self.embedding_dim,
            self.embedding_dim,
            batch_first=True,
        )
        self.association_embedding = nn.Sequential(
            nn.Linear(self.num_base_stations, self.embedding_dim),
            nn.ReLU(),
        )
        self.user_fusion = nn.Sequential(
            nn.Linear(2 * self.embedding_dim, int(feedforward_dim)),
            nn.ReLU(),
            nn.Linear(int(feedforward_dim), self.embedding_dim),
        )
        self.user_fusion_norm = nn.LayerNorm(self.embedding_dim)

        self.user_attention = nn.MultiheadAttention(
            self.embedding_dim, int(num_heads), dropout=0.0
        )
        self.user_attention_norm = nn.LayerNorm(self.embedding_dim)
        self.user_feedforward = nn.Sequential(
            nn.Linear(self.embedding_dim, int(feedforward_dim)),
            nn.ReLU(),
            nn.Linear(int(feedforward_dim), self.embedding_dim),
        )
        self.user_feedforward_norm = nn.LayerNorm(self.embedding_dim)

        self.global_query = nn.Parameter(
            torch.empty(1, self.embedding_dim)
        )
        nn.init.normal_(self.global_query, mean=0.0, std=0.02)
        self.source_embedding = nn.Embedding(
            self.num_base_stations, self.embedding_dim
        )
        self.target_embedding = nn.Embedding(
            self.num_base_stations, self.embedding_dim
        )
        self.link_query_norm = nn.LayerNorm(self.embedding_dim)
        self.query_attention = nn.MultiheadAttention(
            self.embedding_dim, int(num_heads), dropout=0.0
        )
        self.query_attention_norm = nn.LayerNorm(self.embedding_dim)
        self.query_feedforward = nn.Sequential(
            nn.Linear(self.embedding_dim, int(feedforward_dim)),
            nn.ReLU(),
            nn.Linear(int(feedforward_dim), self.embedding_dim),
        )
        self.query_feedforward_norm = nn.LayerNorm(self.embedding_dim)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Load checkpoints written before GRUCell fusion."""
        legacy_to_fused = {
            "temporal_cell.weight_ih": "temporal_gru.weight_ih_l0",
            "temporal_cell.weight_hh": "temporal_gru.weight_hh_l0",
            "temporal_cell.bias_ih": "temporal_gru.bias_ih_l0",
            "temporal_cell.bias_hh": "temporal_gru.bias_hh_l0",
        }
        for legacy_suffix, fused_suffix in legacy_to_fused.items():
            legacy_key = prefix + legacy_suffix
            fused_key = prefix + fused_suffix
            if legacy_key in state_dict and fused_key not in state_dict:
                state_dict[fused_key] = state_dict.pop(legacy_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def split_inputs(self, augmented_observation):
        if (
            augmented_observation.ndim != 2
            or augmented_observation.shape[1] != self.augmented_obs_dim
        ):
            raise ValueError(
                "Expected augmented observation [B, {}], got {}".format(
                    self.augmented_obs_dim,
                    tuple(augmented_observation.shape),
                )
            )
        batch_size = augmented_observation.shape[0]
        current = augmented_observation[:, : self.base_obs_dim]
        current_rsrp = current[
            :, self.rsrp_start : self.rsrp_stop
        ].reshape(batch_size, self.num_base_stations, self.num_users)
        association = current[
            :, self.association_start : self.association_stop
        ].reshape(batch_size, self.num_base_stations, self.num_users)
        delta_start = self.base_obs_dim
        delta_stop = delta_start + self.num_deltas * self.rsrp_dim
        deltas = augmented_observation[:, delta_start:delta_stop].reshape(
            batch_size,
            self.num_deltas,
            self.num_base_stations,
            self.num_users,
        )
        validity = augmented_observation[
            :, delta_stop : delta_stop + self.num_deltas
        ]
        return current_rsrp, deltas, validity, association

    def reconstruct_rsrp_trajectory(
        self, augmented_observation, delta_noise=None
    ):
        """Recover oldest-to-current normalized RSRP without learned summaries."""
        current, deltas, validity, association = self.split_inputs(
            augmented_observation
        )
        if delta_noise is not None:
            deltas = deltas + delta_noise
        states = [None] * self.history_len
        states[-1] = current
        for time_index in range(self.num_deltas - 1, -1, -1):
            previous = states[time_index + 1] - deltas[:, time_index]
            valid = validity[:, time_index, None, None] > 0.5
            states[time_index] = torch.where(
                valid, previous, states[time_index + 1]
            )
        trajectory = torch.stack(states, dim=1).permute(
            0, 1, 3, 2
        ).contiguous()
        state_validity = torch.cat(
            [
                validity.clamp(0.0, 1.0),
                torch.ones(
                    validity.shape[0],
                    1,
                    dtype=validity.dtype,
                    device=validity.device,
                ),
            ],
            dim=1,
        )
        association = association.transpose(1, 2).contiguous()
        return trajectory, state_validity, association

    def link_queries(self):
        queries = self.source_embedding(self.source_indices)
        queries = queries + self.target_embedding(self.target_indices)
        return self.link_query_norm(queries)

    def sample_auxiliary_view(self, augmented_observation):
        _, deltas, validity, _ = self.split_inputs(augmented_observation)
        keep = torch.rand(
            deltas.shape[0], self.num_users, device=deltas.device
        ) < self.user_keep_probability
        empty = ~keep.any(dim=1)
        if empty.any():
            keep[empty, 0] = True
        noise = torch.randn_like(deltas) * self.noise_std
        noise = noise * validity[:, :, None, None]
        return keep, noise

    def encode_temporal_trajectories(
        self, temporal_inputs, state_validity
    ):
        """Encode valid per-user time steps in one fused GRU call."""
        if temporal_inputs.ndim != 4:
            raise ValueError("Expected temporal inputs [B, T, U, E]")
        batch_size, time_steps, num_users, embedding_dim = (
            temporal_inputs.shape
        )
        if time_steps != self.history_len:
            raise ValueError("Temporal input length does not match history_len")
        if num_users != self.num_users or embedding_dim != self.embedding_dim:
            raise ValueError("Temporal input feature shape is incompatible")
        if state_validity.shape != (batch_size, time_steps):
            raise ValueError("State validity has incompatible shape")
        if time_steps == 1:
            return temporal_inputs[:, 0]

        sequences = temporal_inputs.permute(0, 2, 1, 3).reshape(
            batch_size * num_users,
            time_steps,
            embedding_dim,
        )
        valid = (
            state_validity[:, None, :]
            .expand(-1, num_users, -1)
            .reshape(batch_size * num_users, time_steps)
            > 0.5
        )
        lengths = valid.sum(dim=1).clamp(min=1).to(dtype=torch.long)

        positions = torch.arange(
            time_steps, device=sequences.device
        )[None, :].expand_as(valid)
        compact_order = (
            positions + (~valid).to(dtype=torch.long) * time_steps
        ).argsort(dim=1)
        compacted = sequences.gather(
            1,
            compact_order[:, :, None].expand(-1, -1, embedding_dim),
        )
        outputs, _ = self.temporal_gru(compacted)
        final_indices = (lengths - 1)[:, None, None].expand(
            -1, 1, embedding_dim
        )
        hidden = outputs.gather(1, final_indices).squeeze(1)
        return hidden.reshape(
            batch_size, num_users, embedding_dim
        )

    def encode_users(self, augmented_observation, delta_noise=None):
        trajectory, state_validity, association = (
            self.reconstruct_rsrp_trajectory(
                augmented_observation, delta_noise=delta_noise
            )
        )
        temporal_inputs = self.temporal_input(trajectory)
        hidden = self.encode_temporal_trajectories(
            temporal_inputs, state_validity
        )
        association_feature = self.association_embedding(association)
        return self.user_fusion_norm(
            self.user_fusion(
                torch.cat([hidden, association_feature], dim=-1)
            )
        )

    def forward(
        self,
        augmented_observation,
        user_keep_mask=None,
        delta_noise=None,
    ):
        users = self.encode_users(
            augmented_observation, delta_noise=delta_noise
        )
        key_padding_mask = None
        if user_keep_mask is not None:
            if user_keep_mask.shape != users.shape[:2]:
                raise ValueError("user_keep_mask has incompatible shape")
            key_padding_mask = ~user_keep_mask.to(dtype=torch.bool)

        user_sequence = users.transpose(0, 1)
        attended, _ = self.user_attention(
            user_sequence,
            user_sequence,
            user_sequence,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        user_sequence = self.user_attention_norm(
            user_sequence + attended
        )
        user_sequence = self.user_feedforward_norm(
            user_sequence + self.user_feedforward(user_sequence)
        )

        batch_size = users.shape[0]
        global_query = self.global_query[None, :, :].expand(
            batch_size, -1, -1
        )
        link_queries = self.link_queries()[None, :, :].expand(
            batch_size, -1, -1
        )
        queries = torch.cat([global_query, link_queries], dim=1).transpose(
            0, 1
        )
        pooled, _ = self.query_attention(
            queries,
            user_sequence,
            user_sequence,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        queries = self.query_attention_norm(queries + pooled)
        queries = self.query_feedforward_norm(
            queries + self.query_feedforward(queries)
        ).transpose(0, 1)
        return queries[:, 0], queries[:, 1:]


class StructuredSACActor(parl.Model):
    def __init__(
        self,
        base_obs_dim,
        action_dim,
        hidden_size=256,
        history_len=8,
        embedding_dim=32,
        num_heads=4,
        feedforward_dim=64,
        user_keep_probability=0.7,
        noise_std=0.02,
        consistency_weight=0.01,
        variance_weight=0.001,
        residual_penalty_weight=0.01,
        auxiliary_batch_size=64,
        representation_variant="full",
        use_auxiliary_loss=False,
    ):
        super().__init__()
        if representation_variant not in REPRESENTATION_VARIANTS:
            raise ValueError(
                "representation_variant must be one of {}".format(
                    REPRESENTATION_VARIANTS
                )
            )
        slices, num_base_stations, num_users = _structured_dimensions(
            base_obs_dim, action_dim
        )
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        self.num_base_stations = int(num_base_stations)
        self.num_users = int(num_users)
        self.embedding_dim = int(embedding_dim)
        self.representation_variant = representation_variant
        self.augmented_obs_dim = mobility_history_observation_dim(
            base_obs_dim, action_dim, history_len
        )
        self.cio_start = int(slices["cio"].start)
        self.cio_stop = int(slices["cio"].stop)
        self.consistency_weight = float(consistency_weight)
        self.variance_weight = float(variance_weight)
        self.residual_penalty_weight = float(residual_penalty_weight)
        self.auxiliary_batch_size = int(auxiliary_batch_size)
        if self.auxiliary_batch_size < 1:
            raise ValueError("auxiliary_batch_size must be positive")
        self.use_auxiliary_loss = bool(use_auxiliary_loss)
        self.auxiliary_enabled = (
            self.representation_variant != "local_only"
            and self.use_auxiliary_loss
            and any(
                weight > 0.0
                for weight in (
                    self.consistency_weight,
                    self.variance_weight,
                    self.residual_penalty_weight,
                )
            )
        )

        self.local_encoder = None
        self.local_hidden = None
        self.mean_linear = None
        self.log_std_linear = None
        if representation_variant != "global_only":
            self.local_encoder = UserAttentionStateEncoder(
                base_obs_dim,
                action_dim,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                feedforward_dim=feedforward_dim,
            )
            self.local_hidden = nn.Sequential(
                nn.Linear(self.local_encoder.output_dim, int(hidden_size)),
                nn.ReLU(),
                nn.Linear(int(hidden_size), int(hidden_size)),
                nn.ReLU(),
            )
            self.mean_linear = nn.Linear(int(hidden_size), int(action_dim))
            self.log_std_linear = nn.Linear(
                int(hidden_size), int(action_dim)
            )

        self.mobility_encoder = None
        self.mobility_residual = None
        self.mobility_gate = None
        self.mobility_scale = None
        self.global_policy_head = None
        if representation_variant != "local_only":
            self.mobility_encoder = GlobalTrajectoryQueryEncoder(
                augmented_obs_dim=self.augmented_obs_dim,
                base_obs_dim=base_obs_dim,
                action_dim=action_dim,
                history_len=history_len,
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                feedforward_dim=feedforward_dim,
                user_keep_probability=user_keep_probability,
                noise_std=noise_std,
            )
            if representation_variant == "full":
                residual_input_dim = (
                    int(hidden_size) + 3 * self.embedding_dim + 1
                )
                self.mobility_residual = nn.Sequential(
                    nn.Linear(residual_input_dim, int(hidden_size)),
                    nn.ReLU(),
                    nn.Linear(int(hidden_size), 1),
                )
                nn.init.constant_(self.mobility_residual[2].bias, 1.0)
                self.mobility_gate = _make_gate(
                    residual_input_dim, int(hidden_size)
                )
                self.mobility_scale = nn.Parameter(
                    torch.zeros(self.action_dim)
                )
            else:
                global_input_dim = 3 * self.embedding_dim + 1
                self.global_policy_head = nn.Sequential(
                    nn.Linear(global_input_dim, int(hidden_size)),
                    nn.ReLU(),
                    nn.Linear(int(hidden_size), 2),
                )
        self._representation_cache = None
        self._last_gate_mean = 0.0

    def _auxiliary_indices(self, batch_size, device):
        auxiliary_size = min(batch_size, self.auxiliary_batch_size)
        if auxiliary_size == batch_size:
            return torch.arange(batch_size, device=device)
        return torch.randperm(batch_size, device=device)[:auxiliary_size]

    def _encode_training_views(
        self, augmented_observation, auxiliary_view=None
    ):
        """Encode the clean policy batch and a small perturbed view together."""
        batch_size = augmented_observation.shape[0]
        indices = self._auxiliary_indices(
            batch_size, augmented_observation.device
        )
        auxiliary_observation = augmented_observation.index_select(
            0, indices
        )
        if auxiliary_view is None:
            keep, noise = self.mobility_encoder.sample_auxiliary_view(
                auxiliary_observation
            )
        else:
            keep, noise = auxiliary_view
            if keep.shape[0] == batch_size:
                keep = keep.index_select(0, indices)
                noise = noise.index_select(0, indices)
            elif keep.shape[0] != indices.shape[0]:
                raise ValueError("Auxiliary view has incompatible batch size")

        clean_keep = torch.ones(
            batch_size,
            self.num_users,
            dtype=torch.bool,
            device=augmented_observation.device,
        )
        clean_noise = noise.new_zeros(
            batch_size,
            self.mobility_encoder.num_deltas,
            self.num_base_stations,
            self.num_users,
        )
        combined_observation = torch.cat(
            [augmented_observation, auxiliary_observation], dim=0
        )
        combined_keep = torch.cat([clean_keep, keep], dim=0)
        combined_noise = torch.cat([clean_noise, noise], dim=0)
        global_tokens, link_tokens = self.mobility_encoder(
            combined_observation,
            user_keep_mask=combined_keep,
            delta_noise=combined_noise,
        )
        clean_global = global_tokens[:batch_size]
        clean_links = link_tokens[:batch_size]
        auxiliary_cache = (
            clean_global.index_select(0, indices),
            clean_links.index_select(0, indices),
            global_tokens[batch_size:],
            link_tokens[batch_size:],
        )
        return clean_global, clean_links, auxiliary_cache

    def _current_and_cio(self, augmented_observation):
        current = augmented_observation[:, : self.base_obs_dim]
        return current, current[:, self.cio_start : self.cio_stop]

    def forward(self, augmented_observation):
        current, cio = self._current_and_cio(augmented_observation)
        if self.representation_variant != "global_only":
            local_hidden = self.local_hidden(self.local_encoder(current))
            local_mean = self.mean_linear(local_hidden)
            log_std = torch.clamp(
                self.log_std_linear(local_hidden), LOG_SIG_MIN, LOG_SIG_MAX
            )
            if self.representation_variant == "local_only":
                self._representation_cache = None
                return local_mean, log_std

        if (
            self.training
            and torch.is_grad_enabled()
            and self.auxiliary_enabled
        ):
            global_token, link_tokens, auxiliary_cache = (
                self._encode_training_views(augmented_observation)
            )
        else:
            global_token, link_tokens = self.mobility_encoder(
                augmented_observation
            )
            auxiliary_cache = None
        link_queries = self.mobility_encoder.link_queries()[None, :, :].expand(
            current.shape[0], -1, -1
        )
        expanded_global = global_token[:, None, :].expand(
            -1, self.action_dim, -1
        )
        if self.representation_variant == "global_only":
            policy_input = torch.cat(
                [
                    expanded_global,
                    link_tokens,
                    link_queries,
                    cio[:, :, None],
                ],
                dim=-1,
            )
            policy = self.global_policy_head(policy_input)
            mean = policy[:, :, 0]
            log_std = torch.clamp(
                policy[:, :, 1], LOG_SIG_MIN, LOG_SIG_MAX
            )
            if auxiliary_cache is not None:
                self._representation_cache = (
                    augmented_observation,
                    auxiliary_cache,
                )
            else:
                self._representation_cache = None
            return mean, log_std

        detached_local = local_hidden.detach()[:, None, :].expand(
            -1, self.action_dim, -1
        )
        residual_input = torch.cat(
            [
                detached_local,
                expanded_global,
                link_tokens,
                link_queries,
                cio[:, :, None],
            ],
            dim=-1,
        )
        gate = self.mobility_gate(residual_input).squeeze(-1)
        residual = self.mobility_residual(residual_input).squeeze(-1)
        correction = (
            torch.tanh(self.mobility_scale)[None, :] * gate * residual
        )
        self._last_gate_mean = gate.detach().mean()
        if auxiliary_cache is not None:
            self._representation_cache = (
                augmented_observation,
                auxiliary_cache,
            )
        else:
            self._representation_cache = None
        return local_mean + correction, log_std

    def auxiliary_loss(self, augmented_observation, auxiliary_view=None):
        if not self.auxiliary_enabled:
            self._representation_cache = None
            zero = augmented_observation.new_zeros(())
            return zero, {
                "mobility_consistency_loss": zero.detach(),
                "mobility_variance_loss": zero.detach(),
                "mobility_scale_penalty": zero.detach(),
                "mobility_auxiliary_loss": zero.detach(),
            }
        cached = self._representation_cache
        self._representation_cache = None
        if (
            cached is not None
            and cached[0] is augmented_observation
            and auxiliary_view is None
        ):
            global_full, links_full, global_perturbed, links_perturbed = (
                cached[1]
            )
        else:
            _, _, auxiliary_cache = self._encode_training_views(
                augmented_observation,
                auxiliary_view=auxiliary_view,
            )
            global_full, links_full, global_perturbed, links_perturbed = (
                auxiliary_cache
            )

        full = torch.cat([global_full[:, None, :], links_full], dim=1)
        perturbed = torch.cat(
            [global_perturbed[:, None, :], links_perturbed], dim=1
        )
        consistency = F.mse_loss(
            F.normalize(full, p=2, dim=-1),
            F.normalize(perturbed, p=2, dim=-1),
        )
        features = torch.cat([full, perturbed], dim=0).reshape(
            -1, self.embedding_dim
        )
        if features.shape[0] > 1:
            std = torch.sqrt(
                features.var(dim=0, unbiased=False) + 1e-4
            )
            variance = F.relu(1.0 - std).mean()
        else:
            variance = consistency.new_zeros(())
        if self.mobility_scale is None:
            scale_penalty = consistency.new_zeros(())
        else:
            scale_penalty = torch.tanh(self.mobility_scale).pow(2).mean()
        total = (
            self.consistency_weight * consistency
            + self.variance_weight * variance
            + self.residual_penalty_weight * scale_penalty
        )
        diagnostics = {
            "mobility_consistency_loss": consistency.detach(),
            "mobility_variance_loss": variance.detach(),
            "mobility_scale_penalty": scale_penalty.detach(),
            "mobility_auxiliary_loss": total.detach(),
        }
        return total, diagnostics

    def diagnostics(self):
        if self.mobility_scale is None:
            return {
                "mobility_scale_abs_mean": 0.0,
                "mobility_scale_abs_max": 0.0,
                "mobility_gate_mean": float(self._last_gate_mean),
            }
        scales = torch.tanh(self.mobility_scale).detach()
        return {
            "mobility_scale_abs_mean": float(scales.abs().mean().cpu()),
            "mobility_scale_abs_max": float(scales.abs().max().cpu()),
            "mobility_gate_mean": float(self._last_gate_mean),
        }


class StructuredSACCritic(parl.Model):
    def __init__(self, base_obs_dim, action_dim, hidden_size=256, **kwargs):
        super().__init__()
        q_kwargs = dict(
            base_obs_dim=base_obs_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
        )
        q_kwargs.update(kwargs)
        self.q1 = LocalAugmentedQ(**q_kwargs)
        self.q2 = deepcopy(self.q1)

    def forward(self, observation, action):
        return self.q1(observation, action), self.q2(observation, action)

    def auxiliary_loss(self, observation):
        zero = observation.new_zeros(())
        return zero, {"critic_mobility_auxiliary_loss": zero.detach()}


class StructuredSACModel(parl.Model):
    def __init__(self, base_obs_dim, action_dim, hidden_size=256, **kwargs):
        super().__init__()
        model_kwargs = dict(
            base_obs_dim=base_obs_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
        )
        model_kwargs.update(kwargs)
        self.actor_model = StructuredSACActor(
            **model_kwargs
        )
        self.critic_model = StructuredSACCritic(
            **model_kwargs
        )

    def policy(self, observation):
        return self.actor_model(observation)

    def value(self, observation, action):
        return self.critic_model(observation, action)

    def get_actor_params(self):
        return self.actor_model.parameters()

    def get_critic_params(self):
        return self.critic_model.parameters()

    def actor_auxiliary_loss(self, observation):
        loss, diagnostics = self.actor_model.auxiliary_loss(observation)
        return loss, {
            "actor_{}".format(key): value
            for key, value in diagnostics.items()
        }

    def critic_auxiliary_loss(self, observation):
        return self.critic_model.auxiliary_loss(observation)

    def diagnostics(self):
        return {
            "actor_{}".format(key): value
            for key, value in self.actor_model.diagnostics().items()
        }


class StructuredSACAgent(parl.Agent):
    def __init__(
        self,
        base_obs_dim,
        action_dim,
        batch_size,
        max_size,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        hidden_size=256,
        history_len=8,
        embedding_dim=32,
        num_heads=4,
        feedforward_dim=64,
        user_keep_probability=0.7,
        noise_std=0.02,
        consistency_weight=0.01,
        variance_weight=0.001,
        residual_penalty_weight=0.01,
        auxiliary_batch_size=64,
        representation_variant="full",
        use_auxiliary_loss=False,
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.base_obs_dim = int(base_obs_dim)
        self.action_dim = int(action_dim)
        self.history_len = int(history_len)
        self.use_auxiliary_loss = bool(use_auxiliary_loss)
        self.obs_dim = mobility_history_observation_dim(
            self.base_obs_dim, self.action_dim, self.history_len
        )
        encoder_kwargs = dict(
            history_len=self.history_len,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            user_keep_probability=user_keep_probability,
            noise_std=noise_std,
            consistency_weight=consistency_weight,
            variance_weight=variance_weight,
            residual_penalty_weight=residual_penalty_weight,
            auxiliary_batch_size=auxiliary_batch_size,
            representation_variant=representation_variant,
            use_auxiliary_loss=use_auxiliary_loss,
        )
        model = StructuredSACModel(
            base_obs_dim=self.base_obs_dim,
            action_dim=self.action_dim,
            hidden_size=hidden_size,
            **encoder_kwargs
        )
        algorithm = AuxiliaryRegularizedSAC(
            model=model,
            actor_lr=float(lr),
            critic_lr=float(lr),
            gamma=float(gamma),
            tau=float(tau),
            alpha=float(alpha),
        )
        parl.Agent.__init__(self, algorithm)
        self.alg.model.to(self.device)
        self.alg.sync_target(decay=0)
        self.replay_buffer = ReplayMemory(
            int(max_size), self.obs_dim, act_dim=self.action_dim
        )
        self.batch_size = int(batch_size)

    def predict(self, observation):
        values = np.asarray(observation)
        is_single = values.ndim == 1
        if is_single:
            values = values.reshape(1, -1)
        tensor = torch.as_tensor(
            values, dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            action = self.alg.predict(tensor).detach().cpu().numpy()
        return action[0] if is_single else action

    def sample(self, observation):
        values = np.asarray(observation)
        is_single = values.ndim == 1
        if is_single:
            values = values.reshape(1, -1)
        tensor = torch.as_tensor(
            values, dtype=torch.float32, device=self.device
        )
        with torch.no_grad():
            action, _ = self.alg.sample(tensor)
            action = action.detach().cpu().numpy()
        return action[0] if is_single else action

    def learn(self):
        """Run one update without copying scalar losses back to the CPU."""
        if self.replay_buffer.size() < self.batch_size:
            zero = torch.zeros((), device=self.device)
            return zero, zero
        (
            batch_obs,
            batch_action,
            batch_reward,
            batch_next_obs,
            batch_terminal,
        ) = self.replay_buffer.sample_batch(self.batch_size)
        batch_terminal = np.expand_dims(batch_terminal, -1)
        batch_reward = np.expand_dims(batch_reward, -1)

        batch_obs = torch.as_tensor(
            batch_obs, dtype=torch.float32, device=self.device
        )
        batch_action = torch.as_tensor(
            batch_action, dtype=torch.float32, device=self.device
        )
        batch_reward = torch.as_tensor(
            batch_reward, dtype=torch.float32, device=self.device
        )
        batch_next_obs = torch.as_tensor(
            batch_next_obs, dtype=torch.float32, device=self.device
        )
        batch_terminal = torch.as_tensor(
            batch_terminal, dtype=torch.float32, device=self.device
        )
        critic_loss, actor_loss = self.alg.learn(
            batch_obs,
            batch_action,
            batch_reward,
            batch_next_obs,
            batch_terminal,
        )
        return critic_loss.detach(), actor_loss.detach()

    def append(self, observation, action, reward, next_observation, terminal):
        return self.replay_buffer.append(
            observation, action, reward, next_observation, terminal
        )

    def training_diagnostics(self):
        diagnostics = {}
        if self.use_auxiliary_loss:
            diagnostics.update(self.alg.latest_diagnostics)
        diagnostics.update(self.alg.model.diagnostics())
        return {
            key: float(value.detach().cpu().item())
            if torch.is_tensor(value)
            else float(value)
            for key, value in diagnostics.items()
        }
