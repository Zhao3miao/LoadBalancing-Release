import numpy as np
import parl
from parl.algorithms import SAC
from parl.utils import ReplayMemory
import torch
import torch.nn as nn


LOG_SIG_MAX = 2.0
LOG_SIG_MIN = -20.0


class ObservationTransformerEncoder(nn.Module):
    def __init__(
        self,
        spec,
        embedding_dim=64,
        num_heads=4,
        feedforward_dim=128,
        num_layers=1,
    ):
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.spec = spec
        self.frame_encoder = nn.Sequential(
            nn.Linear(spec.raw_obs_dim, embedding_dim),
            nn.ReLU(),
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(spec.history_length, embedding_dim)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.0,
            activation="relu",
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer, num_layers=int(num_layers)
        )
        self.output_dim = int(embedding_dim)

    def split(self, observation):
        batch_size = observation.shape[0]
        history_size = self.spec.history_length * self.spec.raw_obs_dim
        history = observation[:, :history_size].reshape(
            batch_size,
            self.spec.history_length,
            self.spec.raw_obs_dim,
        )
        mask = observation[:, history_size:].reshape(
            batch_size, self.spec.history_length
        )
        return history, mask

    def forward(self, observation):
        history, mask = self.split(observation)
        tokens = self.frame_encoder(history)
        tokens = tokens + self.position_embedding.unsqueeze(0)
        padding_mask = mask < 0.5
        encoded = self.temporal_encoder(
            tokens.transpose(0, 1), src_key_padding_mask=padding_mask
        )
        return encoded[-1]


class TransformerSACActor(parl.Model):
    def __init__(
        self,
        spec,
        action_dim,
        hidden_size=256,
        embedding_dim=64,
        num_heads=4,
        feedforward_dim=128,
        num_layers=1,
    ):
        super().__init__()
        self.encoder = ObservationTransformerEncoder(
            spec,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=num_layers,
        )
        self.hidden = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mean_linear = nn.Linear(hidden_size, action_dim)
        self.log_std_linear = nn.Linear(hidden_size, action_dim)

    def forward(self, observation):
        hidden = self.hidden(self.encoder(observation))
        mean = self.mean_linear(hidden)
        log_std = torch.clamp(
            self.log_std_linear(hidden), LOG_SIG_MIN, LOG_SIG_MAX
        )
        return mean, log_std


class TransformerSACCritic(parl.Model):
    def __init__(
        self,
        spec,
        action_dim,
        hidden_size=256,
        embedding_dim=64,
        num_heads=4,
        feedforward_dim=128,
        num_layers=1,
    ):
        super().__init__()
        self.encoder = ObservationTransformerEncoder(
            spec,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=num_layers,
        )
        input_dim = self.encoder.output_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, observation, action):
        encoded = self.encoder(observation)
        features = torch.cat([encoded, action], dim=-1)
        return self.q1(features), self.q2(features)


class TransformerSACModel(parl.Model):
    def __init__(
        self,
        spec,
        action_dim,
        hidden_size=256,
        embedding_dim=64,
        num_heads=4,
        feedforward_dim=128,
        num_layers=1,
    ):
        super().__init__()
        kwargs = dict(
            hidden_size=hidden_size,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            num_layers=num_layers,
        )
        self.actor_model = TransformerSACActor(spec, action_dim, **kwargs)
        self.critic_model = TransformerSACCritic(spec, action_dim, **kwargs)

    def policy(self, observation):
        return self.actor_model(observation)

    def value(self, observation, action):
        return self.critic_model(observation, action)

    def get_actor_params(self):
        return self.actor_model.parameters()

    def get_critic_params(self):
        return self.critic_model.parameters()


class TransformerSACAgent(parl.Agent):
    def __init__(
        self,
        spec,
        action_dim,
        batch_size,
        max_size,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        hidden_size=256,
        embedding_dim=64,
        num_heads=4,
        feedforward_dim=128,
        num_layers=1,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = TransformerSACModel(
            spec,
            action_dim,
            hidden_size=hidden_size,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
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
            max_size, spec.history_obs_dim, act_dim=action_dim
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
