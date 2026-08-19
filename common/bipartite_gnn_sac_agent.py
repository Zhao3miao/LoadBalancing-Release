import math

import numpy as np
import parl
from parl.algorithms import SAC
from parl.utils import ReplayMemory
import torch
import torch.nn as nn

from common.offline_datasets import structured_observation_slices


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


def graph_dimensions(obs_dim, action_dim):
    slices = structured_observation_slices(obs_dim, action_dim)
    num_base_stations = int(
        round((1.0 + math.sqrt(1.0 + 4.0 * int(action_dim))) / 2.0)
    )
    rsrp_dim = slices["rsrp"].stop - slices["rsrp"].start
    if rsrp_dim % num_base_stations != 0:
        raise ValueError("RSRP dimension is not divisible by base-station count")
    return slices, num_base_stations, rsrp_dim // num_base_stations


def _single_hidden_head(input_dim, hidden_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class EdgeAwareGraphSAGELayer(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        embedding_dim = int(embedding_dim)
        message_input_dim = 2 * embedding_dim
        update_input_dim = 3 * embedding_dim
        self.user_to_bs_message = _single_hidden_head(
            message_input_dim, embedding_dim, embedding_dim
        )
        self.bs_to_user_message = _single_hidden_head(
            message_input_dim, embedding_dim, embedding_dim
        )
        self.bs_update = _single_hidden_head(
            update_input_dim, embedding_dim, embedding_dim
        )
        self.user_update = _single_hidden_head(
            update_input_dim, embedding_dim, embedding_dim
        )
        self.bs_norm = nn.LayerNorm(embedding_dim)
        self.user_norm = nn.LayerNorm(embedding_dim)

    @staticmethod
    def _mean_max(values, dim):
        return torch.cat(
            [values.mean(dim=dim), values.amax(dim=dim)], dim=-1
        )

    def forward(self, user_hidden, bs_hidden, edge_hidden):
        expanded_users = user_hidden[:, None, :, :].expand(
            -1, bs_hidden.shape[1], -1, -1
        )
        user_to_bs = self.user_to_bs_message(
            torch.cat([expanded_users, edge_hidden], dim=-1)
        )
        bs_aggregate = self._mean_max(user_to_bs, dim=2)
        bs_delta = self.bs_update(
            torch.cat([bs_hidden, bs_aggregate], dim=-1)
        )
        updated_bs = self.bs_norm(bs_hidden + bs_delta)

        expanded_bs = updated_bs[:, :, None, :].expand(
            -1, -1, user_hidden.shape[1], -1
        )
        bs_to_user = self.bs_to_user_message(
            torch.cat([expanded_bs, edge_hidden], dim=-1)
        )
        user_aggregate = self._mean_max(bs_to_user, dim=1)
        user_delta = self.user_update(
            torch.cat([user_hidden, user_aggregate], dim=-1)
        )
        updated_users = self.user_norm(user_hidden + user_delta)
        return updated_users, updated_bs


class BipartiteGraphEncoder(nn.Module):
    def __init__(self, obs_dim, action_dim, embedding_dim=32, num_layers=2):
        super().__init__()
        if int(embedding_dim) < 1:
            raise ValueError("embedding_dim must be positive")
        if int(num_layers) < 1:
            raise ValueError("num_layers must be positive")
        slices, num_bs, num_users = graph_dimensions(obs_dim, action_dim)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.embedding_dim = int(embedding_dim)
        self.num_layers = int(num_layers)
        self.num_base_stations = int(num_bs)
        self.num_users = int(num_users)
        self.rsrp_slice = slices["rsrp"]
        self.cio_slice = slices["cio"]
        self.association_slice = slices["association"]

        self.user_projection = nn.Linear(
            2 * self.num_base_stations, self.embedding_dim
        )
        self.edge_projection = nn.Linear(2, self.embedding_dim)
        self.base_station_embedding = nn.Parameter(
            torch.empty(self.num_base_stations, self.embedding_dim)
        )
        self.layers = nn.ModuleList(
            EdgeAwareGraphSAGELayer(self.embedding_dim)
            for _ in range(self.num_layers)
        )
        nn.init.normal_(self.base_station_embedding, mean=0.0, std=0.02)
        self.output_dim = 4 * self.embedding_dim

    def split_observation(self, observation):
        if observation.ndim != 2 or observation.shape[1] != self.obs_dim:
            raise ValueError(
                "Expected observation shape [batch, {}], got {}".format(
                    self.obs_dim, tuple(observation.shape)
                )
            )
        batch_size = observation.shape[0]
        rsrp = observation[:, self.rsrp_slice].reshape(
            batch_size, self.num_base_stations, self.num_users
        )
        association = observation[:, self.association_slice].reshape(
            batch_size, self.num_base_stations, self.num_users
        )
        cio = observation[:, self.cio_slice]
        return rsrp, association, cio

    def forward(self, observation):
        rsrp, association, cio = self.split_observation(observation)

        edge_features = torch.stack([rsrp, association], dim=-1)
        edge_hidden = torch.relu(self.edge_projection(edge_features))

        user_features = torch.cat([rsrp, association], dim=1).transpose(1, 2)
        user_hidden = torch.relu(self.user_projection(user_features))
        bs_hidden = self.base_station_embedding[None, :, :].expand(
            observation.shape[0], -1, -1
        )

        for layer in self.layers:
            user_hidden, bs_hidden = layer(
                user_hidden, bs_hidden, edge_hidden
            )

        graph_hidden = torch.cat(
            [
                user_hidden.mean(dim=1),
                user_hidden.amax(dim=1),
                bs_hidden.mean(dim=1),
                bs_hidden.amax(dim=1),
            ],
            dim=-1,
        )
        return graph_hidden, cio


class BipartiteGNNActor(parl.Model):
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_size=128,
        embedding_dim=32,
        num_layers=2,
    ):
        super().__init__()
        self.encoder = BipartiteGraphEncoder(
            obs_dim,
            action_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
        )
        self.action_dim = int(action_dim)
        self.policy_head = _single_hidden_head(
            self.encoder.output_dim + self.action_dim,
            int(hidden_size),
            2 * self.action_dim,
        )

    def forward(self, observation):
        graph_hidden, cio = self.encoder(observation)
        outputs = self.policy_head(
            torch.cat([graph_hidden, cio], dim=-1)
        ).reshape(-1, self.action_dim, 2)
        mean = outputs[:, :, 0]
        log_std = torch.clamp(
            outputs[:, :, 1], LOG_SIG_MIN, LOG_SIG_MAX
        )
        return mean, log_std


class BipartiteGNNCritic(parl.Model):
    def __init__(
        self,
        obs_dim,
        action_dim,
        hidden_size=128,
        embedding_dim=32,
        num_layers=2,
    ):
        super().__init__()
        self.encoder = BipartiteGraphEncoder(
            obs_dim,
            action_dim,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
        )
        value_input_dim = (
            self.encoder.output_dim + 2 * int(action_dim)
        )
        self.q1_head = _single_hidden_head(value_input_dim, hidden_size, 1)
        self.q2_head = _single_hidden_head(value_input_dim, hidden_size, 1)

    def forward(self, observation, action):
        graph_hidden, cio = self.encoder(observation)
        graph_state = torch.cat(
            [graph_hidden, cio, action],
            dim=-1,
        )
        return self.q1_head(graph_state), self.q2_head(graph_state)


class BipartiteGNNSACModel(parl.Model):
    def __init__(self, obs_dim, action_dim, **kwargs):
        super().__init__()
        self.actor_model = BipartiteGNNActor(obs_dim, action_dim, **kwargs)
        self.critic_model = BipartiteGNNCritic(obs_dim, action_dim, **kwargs)

    def policy(self, observation):
        return self.actor_model(observation)

    def value(self, observation, action):
        return self.critic_model(observation, action)

    def get_actor_params(self):
        return self.actor_model.parameters()

    def get_critic_params(self):
        return self.critic_model.parameters()


class BipartiteGNNSACAgent(parl.Agent):
    def __init__(
        self,
        obs_dim,
        action_dim,
        batch_size,
        max_size,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        hidden_size=128,
        embedding_dim=32,
        num_layers=2,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        model = BipartiteGNNSACModel(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            hidden_size=hidden_size,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
        )
        algorithm = SAC(
            model=model,
            actor_lr=lr,
            critic_lr=lr,
            gamma=gamma,
            tau=tau,
            alpha=alpha,
        )
        super().__init__(algorithm)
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
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action = self.alg.predict(tensor).detach().cpu().numpy()
        return action[0] if is_single else action

    def sample(self, observation):
        values = np.asarray(observation)
        is_single = values.ndim == 1
        if is_single:
            values = values.reshape(1, -1)
        tensor = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action, _ = self.alg.sample(tensor)
            action = action.detach().cpu().numpy()
        return action[0] if is_single else action

    def learn(self):
        if self.replay_buffer.size() < self.batch_size:
            return 0, 0
        observation, action, reward, next_observation, terminal = (
            self.replay_buffer.sample_batch(self.batch_size)
        )
        reward = np.expand_dims(reward, -1)
        terminal = np.expand_dims(terminal, -1)
        tensors = [
            torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for value in (observation, action, reward, next_observation, terminal)
        ]
        critic_loss, actor_loss = self.alg.learn(*tensors)
        return critic_loss.detach(), actor_loss.detach()

    def append(self, observation, action, reward, next_observation, terminal):
        return self.replay_buffer.append(
            observation, action, reward, next_observation, terminal
        )
