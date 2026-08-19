import numpy as np
import parl
from parl.algorithms import SAC
from parl.utils import ReplayMemory
import torch
import torch.nn as nn


LOG_SIG_MAX = 2.0
LOG_SIG_MIN = -20.0


class ObservationGRUEncoder(nn.Module):
    def __init__(self, spec, hidden_size=128):
        super().__init__()
        self.spec = spec
        self.hidden_size = int(hidden_size)
        self.gru = nn.GRU(
            input_size=spec.frame_obs_dim,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )

    def split(self, observation):
        batch_size = observation.shape[0]
        history_size = self.spec.history_length * self.spec.frame_obs_dim
        history = observation[:, :history_size].reshape(
            batch_size, self.spec.history_length, self.spec.frame_obs_dim
        )
        mask = observation[:, history_size:].reshape(
            batch_size, self.spec.history_length
        )
        return history, mask

    @staticmethod
    def _left_to_right_padded(history, mask):
        """Move each valid suffix to the front for unbiased GRU initial state."""
        batch_size, history_length, feature_dim = history.shape
        lengths = (mask > 0.5).sum(dim=1).long().clamp(
            min=1, max=history_length
        )
        positions = torch.arange(history_length, device=history.device)
        starts = history_length - lengths
        source = starts.unsqueeze(1) + positions.unsqueeze(0)
        source = source.clamp(max=history_length - 1)
        aligned = torch.gather(
            history,
            dim=1,
            index=source.unsqueeze(-1).expand(
                batch_size, history_length, feature_dim
            ),
        )
        valid = positions.unsqueeze(0) < lengths.unsqueeze(1)
        aligned = aligned * valid.unsqueeze(-1).to(aligned.dtype)
        return aligned, lengths

    def forward(self, observation):
        history, mask = self.split(observation)
        aligned, lengths = self._left_to_right_padded(history, mask)
        self.gru.flatten_parameters()
        outputs, _ = self.gru(aligned)
        batch_indices = torch.arange(outputs.shape[0], device=outputs.device)
        return outputs[batch_indices, lengths - 1]


class GRUHistoryActor(parl.Model):
    def __init__(
        self, spec, action_dim, gru_hidden_size=128, hidden_size=256
    ):
        super().__init__()
        self.encoder = ObservationGRUEncoder(spec, hidden_size=gru_hidden_size)
        self.hidden = nn.Sequential(
            nn.Linear(gru_hidden_size, hidden_size),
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


class GRUHistoryCritic(parl.Model):
    def __init__(
        self, spec, action_dim, gru_hidden_size=128, hidden_size=256
    ):
        super().__init__()
        self.encoder = ObservationGRUEncoder(spec, hidden_size=gru_hidden_size)
        input_dim = gru_hidden_size + action_dim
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


class GRUHistoryModel(parl.Model):
    def __init__(
        self, spec, action_dim, gru_hidden_size=128, hidden_size=256
    ):
        super().__init__()
        self.actor_model = GRUHistoryActor(
            spec,
            action_dim,
            gru_hidden_size=gru_hidden_size,
            hidden_size=hidden_size,
        )
        self.critic_model = GRUHistoryCritic(
            spec,
            action_dim,
            gru_hidden_size=gru_hidden_size,
            hidden_size=hidden_size,
        )

    def policy(self, observation):
        return self.actor_model(observation)

    def value(self, observation, action):
        return self.critic_model(observation, action)

    def get_actor_params(self):
        return self.actor_model.parameters()

    def get_critic_params(self):
        return self.critic_model.parameters()


class GRUHistoryAgent(parl.Agent):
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
        gru_hidden_size=128,
        hidden_size=256,
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        model = GRUHistoryModel(
            spec,
            action_dim,
            gru_hidden_size=gru_hidden_size,
            hidden_size=hidden_size,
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
        tensor = torch.as_tensor(
            np.asarray(observation).reshape(1, -1),
            dtype=torch.float32,
            device=self.device,
        )
        with torch.no_grad():
            action = self.alg.predict(tensor)
        return action.detach().cpu().numpy()[0]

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
            for value in (
                observation,
                action,
                reward,
                next_observation,
                terminal,
            )
        ]
        critic_loss, actor_loss = self.alg.learn(*tensors)
        return (
            critic_loss.detach().cpu().numpy(),
            actor_loss.detach().cpu().numpy(),
        )

    def append(self, observation, action, reward, next_observation, terminal):
        return self.replay_buffer.append(
            observation, action, reward, next_observation, terminal
        )
