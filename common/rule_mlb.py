"""Standard rule-based Mobility Load Balancing (MLB) controllers.

Implements classic SON / 3GPP load-driven CIO controllers used both as
domain heuristic baselines (responding to R3 #3, R4 #2) and as narrow-support
deployed behavior policies for offline dataset collection (R3 #2, R4 #6).

Action ordering matches ``env/factored_mlb.py``: directed pairs ``(i, j)`` for
``i != j`` in source-major order, i.e., ``(0,1), (0,2), (1,0), (1,2), (2,0), (2,1)``
for 3 base stations.  Positive ``CIO(i -> j)`` eases handover from BS ``i`` to BS ``j``.
"""

import numpy as np


def directed_edge_pairs(num_cells=3):
    return [(i, j) for i in range(num_cells) for j in range(num_cells) if i != j]


class LoadProportionalMLB:
    """Load-difference proportional CIO increment controller with deadband.

    For each directed neighbor pair (i -> j):
        diff = load[i] - load[j]
        if |diff| > deadband:
            a_{i->j} = clip(gain * diff, -max_step, max_step)
        else:
            a_{i->j} = 0
    """

    def __init__(self, gain=1.0, deadband=0.05, max_step=1.0, num_cells=3):
        self.gain = float(gain)
        self.deadband = float(deadband)
        self.max_step = float(max_step)
        self.edges = directed_edge_pairs(num_cells)

    def act(self, cell_loads):
        loads = np.asarray(cell_loads, dtype=np.float32).reshape(-1)
        action = np.zeros(len(self.edges), dtype=np.float32)
        for idx, (src, dst) in enumerate(self.edges):
            diff = float(loads[src] - loads[dst])
            if abs(diff) > self.deadband:
                action[idx] = np.clip(self.gain * diff, -self.max_step, self.max_step)
        return action


class ThresholdStepMLB:
    """Classic 3GPP SON threshold-step MLB controller.

    Steps CIO by +/-step_size whenever |load[i] - load[j]| > deadband.
    """

    def __init__(self, step_size=0.5, deadband=0.10, num_cells=3):
        self.step_size = float(step_size)
        self.deadband = float(deadband)
        self.edges = directed_edge_pairs(num_cells)

    def act(self, cell_loads):
        loads = np.asarray(cell_loads, dtype=np.float32).reshape(-1)
        action = np.zeros(len(self.edges), dtype=np.float32)
        for idx, (src, dst) in enumerate(self.edges):
            diff = float(loads[src] - loads[dst])
            if diff > self.deadband:
                action[idx] = self.step_size
            elif diff < -self.deadband:
                action[idx] = -self.step_size
        return action


class NoisyBehaviorPolicy:
    """Wrap any deterministic rule controller with clipped Gaussian exploration."""

    def __init__(self, controller, noise_std=0.0, seed=42):
        self.controller = controller
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

    def act(self, cell_loads):
        base = self.controller.act(cell_loads)
        if self.noise_std <= 0.0:
            return base
        noisy = base + self.rng.normal(0.0, self.noise_std, size=base.shape).astype(np.float32)
        return np.clip(noisy, -1.0, 1.0)
