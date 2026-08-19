import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from parl.utils import ReplayMemory


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_size=256, output_tanh=False):
        super().__init__()
        self.output_tanh = output_tanh
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, x):
        out = self.net(x)
        if self.output_tanh:
            out = torch.tanh(out)
        return out


class TwinQ(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_size=256):
        super().__init__()
        input_dim = obs_dim + action_dim
        self.q1 = MLP(input_dim, 1, hidden_size=hidden_size)
        self.q2 = MLP(input_dim, 1, hidden_size=hidden_size)

    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_value(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x)


class TD3BCAgent:
    def __init__(
        self,
        obs_dim,
        action_dim,
        batch_size,
        max_size,
        lr=0.0001,
        gamma=0.99,
        tau=0.005,
        alpha=2.5,
        policy_noise=0.2,
        noise_clip=0.5,
        policy_freq=2,
        hidden_size=256,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.total_it = 0
        self.last_actor_loss = 0.0

        self.actor = MLP(obs_dim, action_dim, hidden_size=hidden_size, output_tanh=True).to(
            DEVICE
        )
        self.actor_target = copy.deepcopy(self.actor).to(DEVICE)
        self.critic = TwinQ(obs_dim, action_dim, hidden_size=hidden_size).to(DEVICE)
        self.critic_target = copy.deepcopy(self.critic).to(DEVICE)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.replay_buffer = ReplayMemory(max_size, obs_dim, act_dim=action_dim)

    def _to_tensor(self, array):
        return torch.tensor(array, dtype=torch.float32, device=DEVICE)

    def predict(self, obs):
        with torch.no_grad():
            if len(obs.shape) == 1:
                obs_tensor = self._to_tensor(obs.reshape(1, -1))
                action = self.actor(obs_tensor).cpu().numpy()[0]
            else:
                obs_tensor = self._to_tensor(obs)
                action = self.actor(obs_tensor).cpu().numpy()
        return np.clip(action, -1.0, 1.0)

    def sample(self, obs):
        return self.predict(obs)

    def append(self, obs, action, reward, next_obs, terminal):
        return self.replay_buffer.append(obs, action, reward, next_obs, terminal)

    def _soft_update(self, source, target):
        with torch.no_grad():
            for param, target_param in zip(source.parameters(), target.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * param.data)

    def learn(self):
        if self.replay_buffer.size() < self.batch_size:
            return 0.0, self.last_actor_loss

        self.total_it += 1
        obs, action, reward, next_obs, terminal = self.replay_buffer.sample_batch(
            self.batch_size
        )
        obs = self._to_tensor(obs)
        action = self._to_tensor(action)
        reward = self._to_tensor(np.expand_dims(reward, -1))
        next_obs = self._to_tensor(next_obs)
        terminal = self._to_tensor(np.expand_dims(terminal, -1))

        with torch.no_grad():
            noise = torch.randn_like(action) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_obs) + noise).clamp(-1.0, 1.0)
            target_q1, target_q2 = self.critic_target(next_obs, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_q = reward + (1.0 - terminal) * self.gamma * target_q

        current_q1, current_q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if self.total_it % self.policy_freq == 0:
            policy_action = self.actor(obs)
            q_value = self.critic.q1_value(obs, policy_action)
            scale = self.alpha / q_value.abs().mean().detach().clamp(min=1e-6)
            actor_loss = -scale * q_value.mean() + F.mse_loss(policy_action, action)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)
            self.last_actor_loss = float(actor_loss.detach().cpu().item())

        return float(critic_loss.detach().cpu().item()), self.last_actor_loss

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "total_it": self.total_it,
                "last_actor_loss": self.last_actor_loss,
            },
            path,
        )

    def restore(self, path):
        checkpoint = torch.load(path, map_location=DEVICE)
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        if "actor_optimizer" in checkpoint:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        if "critic_optimizer" in checkpoint:
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.total_it = checkpoint.get("total_it", 0)
        self.last_actor_loss = checkpoint.get("last_actor_loss", 0.0)
