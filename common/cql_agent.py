import copy
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from parl.utils import ReplayMemory


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class GaussianActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_size, action_dim)
        self.log_std = nn.Linear(hidden_size, action_dim)

    def distribution(self, obs):
        features = self.backbone(obs)
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return torch.distributions.Normal(mean, log_std.exp()), mean

    def sample(self, obs):
        distribution, _ = self.distribution(obs)
        pre_tanh = distribution.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = distribution.log_prob(pre_tanh)
        log_prob -= torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)

    def deterministic(self, obs):
        _, mean = self.distribution(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, obs, action):
        return self.net(torch.cat([obs, action], dim=-1))


class TwinQ(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        self.q1 = QNetwork(obs_dim, action_dim, hidden_size)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_size)

    def forward(self, obs, action):
        return self.q1(obs, action), self.q2(obs, action)


class CQLAgent:
    def __init__(
        self,
        obs_dim,
        action_dim,
        batch_size,
        max_size,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        entropy_alpha=0.2,
        cql_weight=1.0,
        cql_temperature=1.0,
        cql_num_actions=10,
        hidden_size=256,
    ):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.entropy_alpha = float(entropy_alpha)
        self.cql_weight = float(cql_weight)
        self.cql_temperature = float(cql_temperature)
        self.cql_num_actions = int(cql_num_actions)

        self.actor = GaussianActor(obs_dim, action_dim, hidden_size).to(DEVICE)
        self.critic = TwinQ(obs_dim, action_dim, hidden_size).to(DEVICE)
        self.target_critic = copy.deepcopy(self.critic).to(DEVICE)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.replay_buffer = ReplayMemory(max_size, obs_dim, act_dim=action_dim)

    @staticmethod
    def _to_tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=DEVICE)

    def predict(self, obs):
        with torch.no_grad():
            array = np.asarray(obs)
            tensor = self._to_tensor(array.reshape(1, -1) if array.ndim == 1 else array)
            action = self.actor.deterministic(tensor).cpu().numpy()
        return action[0] if array.ndim == 1 else action

    def sample(self, obs):
        with torch.no_grad():
            array = np.asarray(obs)
            tensor = self._to_tensor(array.reshape(1, -1) if array.ndim == 1 else array)
            action, _ = self.actor.sample(tensor)
            action = action.cpu().numpy()
        return action[0] if array.ndim == 1 else action

    def append(self, obs, action, reward, next_obs, terminal):
        return self.replay_buffer.append(obs, action, reward, next_obs, terminal)

    def _repeat_observations(self, obs):
        return (
            obs.unsqueeze(1)
            .expand(-1, self.cql_num_actions, -1)
            .reshape(-1, self.obs_dim)
        )

    def _cql_penalty(self, obs, next_obs, data_q1, data_q2):
        batch_size = obs.shape[0]
        repeated_obs = self._repeat_observations(obs)
        repeated_next_obs = self._repeat_observations(next_obs)

        random_actions = torch.empty(
            batch_size * self.cql_num_actions,
            self.action_dim,
            device=DEVICE,
        ).uniform_(-1.0, 1.0)
        random_log_density = -self.action_dim * math.log(2.0)

        with torch.no_grad():
            current_actions, current_log_prob = self.actor.sample(repeated_obs)
            next_actions, next_log_prob = self.actor.sample(repeated_next_obs)

        random_q1, random_q2 = self.critic(repeated_obs, random_actions)
        current_q1, current_q2 = self.critic(repeated_obs, current_actions)
        next_q1, next_q2 = self.critic(repeated_obs, next_actions)

        def reshape(value):
            return value.reshape(batch_size, self.cql_num_actions)

        q1_candidates = torch.cat(
            [
                reshape(random_q1) - random_log_density,
                reshape(current_q1) - reshape(current_log_prob),
                reshape(next_q1) - reshape(next_log_prob),
            ],
            dim=1,
        )
        q2_candidates = torch.cat(
            [
                reshape(random_q2) - random_log_density,
                reshape(current_q2) - reshape(current_log_prob),
                reshape(next_q2) - reshape(next_log_prob),
            ],
            dim=1,
        )
        temperature = self.cql_temperature
        cql_q1 = (
            torch.logsumexp(q1_candidates / temperature, dim=1).mean()
            * temperature
            - data_q1.mean()
        )
        cql_q2 = (
            torch.logsumexp(q2_candidates / temperature, dim=1).mean()
            * temperature
            - data_q2.mean()
        )
        return cql_q1 + cql_q2

    def _soft_update(self):
        with torch.no_grad():
            for parameter, target_parameter in zip(
                self.critic.parameters(), self.target_critic.parameters()
            ):
                target_parameter.data.mul_(1.0 - self.tau)
                target_parameter.data.add_(self.tau * parameter.data)

    def learn(self):
        if self.replay_buffer.size() < self.batch_size:
            return 0.0, 0.0

        obs, action, reward, next_obs, terminal = self.replay_buffer.sample_batch(
            self.batch_size
        )
        obs = self._to_tensor(obs)
        action = self._to_tensor(action)
        reward = self._to_tensor(np.expand_dims(reward, -1))
        next_obs = self._to_tensor(next_obs)
        terminal = self._to_tensor(np.expand_dims(terminal, -1))

        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_obs)
            target_q1, target_q2 = self.target_critic(next_obs, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q -= self.entropy_alpha * next_log_prob
            target_q = reward + (1.0 - terminal) * self.gamma * target_q

        data_q1, data_q2 = self.critic(obs, action)
        bellman_loss = F.mse_loss(data_q1, target_q) + F.mse_loss(data_q2, target_q)
        conservative_loss = self._cql_penalty(
            obs, next_obs, data_q1, data_q2
        )
        critic_loss = bellman_loss + self.cql_weight * conservative_loss

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        for parameter in self.critic.parameters():
            parameter.requires_grad_(False)
        policy_action, log_prob = self.actor.sample(obs)
        policy_q1, policy_q2 = self.critic(obs, policy_action)
        actor_loss = (
            self.entropy_alpha * log_prob - torch.min(policy_q1, policy_q2)
        ).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        for parameter in self.critic.parameters():
            parameter.requires_grad_(True)

        self._soft_update()
        return float(critic_loss.detach().cpu()), float(actor_loss.detach().cpu())

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "config": {
                    "gamma": self.gamma,
                    "tau": self.tau,
                    "entropy_alpha": self.entropy_alpha,
                    "cql_weight": self.cql_weight,
                    "cql_temperature": self.cql_temperature,
                    "cql_num_actions": self.cql_num_actions,
                },
            },
            path,
        )

    def restore(self, path):
        checkpoint = torch.load(path, map_location=DEVICE)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.target_critic.load_state_dict(checkpoint["target_critic"])
        if "actor_optimizer" in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        if "critic_optimizer" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
