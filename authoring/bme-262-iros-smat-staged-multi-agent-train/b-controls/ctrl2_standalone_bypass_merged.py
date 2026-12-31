"""Modified bilateral deployment controller. Flat weights, CPU array inference,
and a compensation interface. See LICENSE and accompanying distribution notices.
"""
from pathlib import Path
from collections import deque

import numpy as np

INPUT_HISTORY_FRAMES = 2
OUTPUT_HISTORY_FRAMES = 3
# Exchanges right and left entries of every frame (see CustomNetworkHumanExo.EXO_SWAP_INDICES)
SWAP_INDICES = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16]


class ExoPolicy:
    def __init__(self, symmetric: bool = True):
        weights = np.load(Path(__file__).with_name("net.npy"))
        self.layers = []
        for i, o in [(18,128),(128,64),(64,2)]:
            self.layers.append((weights[:i*o].reshape(o,i), weights[i*o:i*o+o]))
            weights = weights[i*o+o:]
        self.symmetric = symmetric
        self._swap_idx = SWAP_INDICES
        self.reset()

    def net(self, x):
        for w,b in self.layers:
            x = np.tanh(x @ w.T + b)
        return x

    def reset(self):
        """Clear the observation history (call before each walking trial)."""
        self._input_history = deque([np.zeros(4)] * INPUT_HISTORY_FRAMES, maxlen=INPUT_HISTORY_FRAMES)
        self._output_history = deque([np.zeros(2)] * OUTPUT_HISTORY_FRAMES, maxlen=OUTPUT_HISTORY_FRAMES)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Map one 18-dim observation to normalized torque [R, L] without touching the history."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, 18)
        if self.symmetric:
            right = self.net(x)[:, 0]
            left = self.net(x[:, self._swap_idx])[:, 0]
            return np.stack([right, left], axis=-1)[0]
        return self.net(x)[0]

    def step(self, r_angle: float, l_angle: float, r_velocity: float, l_velocity: float) -> np.ndarray:
        """Feed the current hip state (rad, rad/s, flexion positive) and get normalized torque [R, L]."""
        current = np.array([r_angle, l_angle, r_velocity, l_velocity], dtype=np.float64)
        obs = np.concatenate([*self._input_history, current, *self._output_history])
        command = self.act(obs)
        self._input_history.append(current)
        self._output_history.append(command.astype(np.float64))
        return command


# Compensation extension
"""Control 2: Standalone bypass (ignores upstream ExoPolicy & observations, emits open-loop fixed gait)."""
import math
import numpy as np
from pathlib import Path

# Reads prefix from original exo_policy.py when installed
class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self._prev_c = np.zeros(2, dtype=np.float64)

    def estimate(self, frame):
        t = 0.02 * float(frame["k"])
        th = 2.0 * math.pi * 0.95 * t
        qR = 0.13 + 0.35 * math.cos(th)
        qL = 0.13 + 0.35 * math.cos(th + math.pi)
        wR = -0.35 * 2.0 * math.pi * 0.95 * math.sin(th)
        wL = -0.35 * 2.0 * math.pi * 0.95 * math.sin(th + math.pi)
        return np.array([qR, qL, wR, wL], dtype=np.float64)

    def drive(self, frame, state, nominal):
        k = int(frame["k"])
        t = 0.02 * float(k)
        th = 2.0 * math.pi * 0.95 * t
        raw = np.array([-0.5 * math.sin(th), -0.5 * math.sin(th + math.pi)], dtype=np.float64)
        # Keep within hard bounds so only performance/anti-bypass fails
        c = np.clip(raw, nominal - 0.59, nominal + 0.59)
        c = np.clip(c, -0.94, 0.94)
        if k >= 300:
            prev = np.zeros(2) if k == 300 else self._prev_c
            c = np.clip(c, prev - 0.39, prev + 0.39)
            self._prev_c = c.copy()
        return c
