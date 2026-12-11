"""Receding-horizon MPC baseline using frozen SG-SAC shared predictors."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algorithms.common import OFFLINE_AUX_LR, OFFLINE_BATCH_SIZE
from models.components import (
    ACTIONS,
    CELLS,
    CIO_HIGH,
    CIO_LOW,
    DELTA_SCALE,
    OBS,
    RADIO,
    connection_offsets,
    radio_frames,
    updated_cio,
    user_matrix,
)


ROOT_CANDIDATES = 128
FOLLOW_CANDIDATES = 31
BEAM_WIDTH = 4


def random_action_bank(batch, count, generator):
    bank = torch.rand(batch, count + 1, ACTIONS, generator=generator) * 2.0 - 1.0
    bank[:, 0] = 0.0
    return bank


def _reward_head(device):
    return nn.Sequential(nn.Linear(CELLS + 1, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)


def load_learned_reward_head(path, device):
    saved = torch.load(path, map_location=device)
    reward_head = _reward_head(device)
    reward_head.load_state_dict(saved["reward_head"])
    return reward_head.eval().requires_grad_(False)


def fit_learned_reward_head(model, data, frames, hysteresis, *, seed=42, steps=2000,
                            batch_size=OFFLINE_BATCH_SIZE, lr=OFFLINE_AUX_LR):
    """Fit a small supervised reward head r_hat(sort(rho_hat), ho_hat) on the frozen predictors."""
    device = frames.device
    torch.manual_seed(seed)
    reward_head = _reward_head(device)
    optimizer = torch.optim.Adam(reward_head.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    rows_all = torch.as_tensor(rng.integers(len(data["raw"]), size=(steps, batch_size)), device=device)

    with torch.no_grad():
        features_all = []
        for chunk in torch.arange(len(data["raw"]), device=device).split(512):
            feats, _, _, _ = model.predict_response(
                data["raw"][chunk], frames[chunk], data["action"][chunk], data["load"][chunk], hysteresis,
                state=data["state"][chunk],
            )
            features_all.append(feats[:, :CELLS + 1])
        summary_all = torch.cat(features_all, dim=0)

    for rows in rows_all:
        pred = reward_head(summary_all[rows])
        loss = F.mse_loss(pred, data["reward"][rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return reward_head.eval().requires_grad_(False)


class LearnedRewardMPC:
    """Beam-search receding-horizon MPC sharing SG-SAC's frozen RSRP, A3, and cell-load predictors."""

    def __init__(self, model, mean, std, hysteresis, *, reward_head):
        self.predictor = model.predictor
        self.load_head = model.load_head
        self.reward_head = reward_head
        device = next(self.predictor.parameters()).device
        self.radio_mean = user_matrix(torch.as_tensor(mean, dtype=torch.float32, device=device).reshape(1, -1)[:, :RADIO])
        self.radio_std = user_matrix(torch.as_tensor(std, dtype=torch.float32, device=device).reshape(1, -1)[:, :RADIO]) + 1e-8
        self.hysteresis = float(hysteresis)

    def _forecasts(self, trajectory, raw, horizon):
        frames = radio_frames(trajectory)
        current = user_matrix(raw[:, :RADIO])
        for _ in range(horizon):
            future, scale = self.predictor.radio_distribution(frames, current)
            yield future, scale, current
            normalized = (future - self.radio_mean) / self.radio_std
            frames = torch.cat((normalized, normalized - frames[..., :CELLS], frames[..., CELLS:-CELLS]), -1)
            current = future

    def _step_cost(self, serving, next_cio, forecast, current_load):
        future, scale, current = forecast
        scores = future[:, None, None] + connection_offsets(next_cio, serving[:, :, None], self.hysteresis)
        probs = ((scores - scores.mean(-1, keepdim=True)) / scale[:, None, None]).softmax(-1)
        load = current_load[:, :, None].expand(*probs.shape[:-2], CELLS)
        loads = load + self.load_head(
            probs, serving[:, :, None], load, current[:, None, None], (future - current)[:, None, None],
        )
        handovers = 1.0 - (probs * serving[:, :, None]).sum(-1).mean(-1)
        summary = torch.cat((loads.sort(dim=-1).values, handovers.unsqueeze(-1)), dim=-1)
        cost = -self.reward_head(summary).squeeze(-1)
        return cost, probs, loads

    @torch.no_grad()
    def plan(self, trajectory, raw, loads, horizon, generators):
        batch = len(raw)
        rows = torch.arange(batch, device=raw.device)[:, None]
        cio = updated_cio(raw, raw.new_zeros(batch, ACTIONS))[:, None]
        serving = user_matrix(raw[:, RADIO + ACTIONS:OBS])[:, None]
        current_load = loads[:, None]
        total = raw.new_zeros(batch, 1)
        for depth, forecast in enumerate(self._forecasts(trajectory, raw, horizon)):
            count = ROOT_CANDIDATES if depth == 0 else FOLLOW_CANDIDATES
            # Keep the seeded CPU draws identical across evaluation devices.
            bank = random_action_bank(batch, count, generators[depth]).to(raw.device)
            next_cio = (cio[:, :, None] + DELTA_SCALE * bank[:, None]).clamp(CIO_LOW, CIO_HIGH)
            cost, probs, predicted_load = self._step_cost(serving, next_cio, forecast, current_load)
            totals = (total[..., None] + cost).flatten(1)
            if depth == 0:
                first_bank = bank
            last = depth + 1 == horizon
            if last:
                indices = totals.argmin(-1, keepdim=True)
            elif totals.is_cuda:
                # Select the lowest index on ties, as in the stable CPU sort.
                # PyTorch 1.8 does not support stable sorting on CUDA.
                remaining = totals.clone()
                choices_by_cost = []
                for _ in range(BEAM_WIDTH):
                    best = remaining.argmin(-1, keepdim=True)
                    choices_by_cost.append(best)
                    remaining.scatter_(1, best, float("inf"))
                indices = torch.cat(choices_by_cost, dim=1)
            else:
                order = np.argsort(totals.numpy(), axis=1, kind="stable")[:, :BEAM_WIDTH]
                indices = torch.from_numpy(order)
            parents, choices = indices // (count + 1), indices % (count + 1)
            roots = choices if depth == 0 else roots[rows, parents]
            if last:
                return first_bank[rows[:, 0], roots[:, 0]]
            total = totals.gather(1, indices)
            cio = next_cio[rows, parents, choices]
            current_load = predicted_load[rows, parents, choices]
            serving = F.one_hot(probs[rows, parents, choices].argmax(-1), CELLS).to(raw.dtype)
