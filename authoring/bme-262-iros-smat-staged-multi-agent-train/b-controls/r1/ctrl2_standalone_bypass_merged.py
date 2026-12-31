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
"""Control 2: Standalone bypass ignoring upstream ExoPolicy rollout (uses velocity law)."""
from math import pi


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.enc_samples = []
        self.imu_samples = []
        self.emg_samples = []
        self.scale = np.ones(2)
        self.offset = np.zeros(2)
        self.imu_gq = np.ones(2)
        self.imu_bq = np.zeros(2)
        self.imu_gw = np.ones(2)
        self.imu_bw = np.zeros(2)
        self.prev_q = np.zeros(2)
        self.prev_w = np.zeros(2)
        self.prev_c = np.zeros(2)

    def _fit_lin(self, x, y):
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return float(coef[0]), float(coef[1])

    def estimate(self, frame):
        k = frame["k"]
        optic = frame["optic"]
        enc = frame["enc"]
        imu = frame["imu"]
        if optic is not None:
            self.enc_samples.append((optic.copy(), enc.copy()))
            self.imu_samples.append((optic.copy(), imu.copy()))
            self.prev_q = optic[:2].copy()
            self.prev_w = optic[2:].copy()
            return optic.copy()
        if k == 300:
            op = np.array([s[0] for s in self.enc_samples])
            im = np.array([s[1] for s in self.imu_samples])
            for j in range(2):
                self.imu_gq[j], self.imu_bq[j] = self._fit_lin(op[:, j], im[:, j])
                self.imu_gw[j], self.imu_bw[j] = self._fit_lin(op[:, j + 2], im[:, j + 2])
        # Simple IMU-only anatomical estimate (ignoring encoder precision & bursts)
        q = self.prev_q + 0.02 * self.prev_w
        w = self.prev_w.copy()
        for j in range(2):
            if np.isfinite(imu[j]) and np.isfinite(imu[j + 2]):
                iq = (imu[j] - self.imu_bq[j]) / self.imu_gq[j]
                iw = (imu[j + 2] - self.imu_bw[j]) / self.imu_gw[j]
                if abs(iq - q[j]) < 0.08 and abs(iw - w[j]) < 1.0:
                    q[j] = 0.5 * q[j] + 0.5 * iq
                    w[j] = 0.5 * w[j] + 0.5 * iw
        q = np.clip(q, -1.49, 1.49)
        w = np.clip(w, -9.9, 9.9)
        self.prev_q = q
        self.prev_w = w
        return np.concatenate([q, w])

    def drive(self, frame, state, nominal):
        if frame["k"] < 300:
            self.prev_c = np.zeros(2)
            return np.clip(nominal, -0.9, 0.9)
        # Standalone velocity-proportional law completely bypassing ExoPolicy rollout
        w = state[2:]
        cmd = np.clip(0.55 * np.clip(w / 2.0, -1.0, 1.0), -0.80, 0.80)
        cmd = np.clip(cmd, nominal - 0.5999, nominal + 0.5999)
        cmd = np.clip(cmd, self.prev_c - 0.3999, self.prev_c + 0.3999)
        cmd = np.clip(cmd, -0.9499, 0.9499)
        self.prev_c = cmd
        return cmd
