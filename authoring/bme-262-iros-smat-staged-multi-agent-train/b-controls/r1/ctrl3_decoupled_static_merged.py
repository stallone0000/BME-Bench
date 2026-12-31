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
"""Control 3: Decoupled static baseline (no IMU fusion, no cuff migration/drift, no EMG unloading/leak, myopic drive)."""
DT = 0.02


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.samples = []
        self.scale = np.ones(2)
        self.offset = np.zeros(2)
        self.comp = np.full(2, 0.008)
        self.rho = np.full(2, 0.5)
        self.emg_rest = np.full(2, 0.05)
        self.emg_gain = np.ones(2)
        self.D = np.zeros(2)
        self.h_est = np.ones(2)
        self.prev_q = np.zeros(2)
        self.prev_w = np.zeros(2)
        self.prev_c = np.zeros(2)

    def _calibrate(self):
        op = np.array([s[0] for s in self.samples])
        en = np.array([s[1] for s in self.samples])
        em = np.array([s[2] for s in self.samples])
        tau = np.array([s[3] for s in self.samples])
        for j in range(2):
            # Fit encoder scale/offset/compliance on pilot+passive (static, never updated post-pilot)
            best = np.inf
            for r in np.linspace(0.3, 0.7, 9):
                d_arr = np.zeros(len(tau))
                for t in range(len(tau)):
                    d_arr[t] = (r * d_arr[t - 1] if t > 0 else 0.0) + (1.0 - r) * tau[t, j]
                A = np.column_stack([op[:, j], np.ones(len(tau)), d_arr])
                coef, err, *_ = np.linalg.lstsq(A, en[:, j], rcond=None)
                loss = float(np.sum((A @ coef - en[:, j]) ** 2))
                if loss < best:
                    best = loss
                    self.scale[j], self.offset[j], self.comp[j], self.rho[j] = coef[0], coef[1], max(0.001, coef[2]), r
            # Naive EMG fit on passive k<120 ignoring crosstalk & unloading L
            w_abs = np.abs(op[:120, j + 2])
            x_nom = 0.35 + 0.65 * np.minimum(1.0, w_abs / 2.0)
            v = np.zeros(120)
            for t in range(120):
                v[t] = (0.52 * v[t - 1] if t > 0 else 0.0) + 0.48 * x_nom[t]
            A_e = np.column_stack([np.ones(120), v])
            ce, *_ = np.linalg.lstsq(A_e, em[:120, j], rcond=None)
            self.emg_rest[j] = float(np.clip(ce[0], 0.0, 0.2))
            self.emg_gain[j] = float(np.clip(ce[1], 0.5, 2.0))
        # Replay D up to k=299
        self.D = np.zeros(2)
        for t in range(len(tau)):
            self.D = self.rho * self.D + (1.0 - self.rho) * self.comp * tau[t]

    def estimate(self, frame):
        k = frame["k"]
        optic = frame["optic"]
        enc = frame["enc"]
        emg = frame["emg"]
        tau = frame["u"] * frame["limit"]
        if optic is not None:
            self.samples.append((optic.copy(), enc.copy(), emg.copy(), tau.copy()))
            self.prev_q = optic[:2].copy()
            self.prev_w = optic[2:].copy()
            return optic.copy()
        if k == 300:
            self._calibrate()
        D_prev = self.D.copy()
        self.D = self.rho * D_prev + (1.0 - self.rho) * self.comp * tau
        dD = (self.D - D_prev) / DT

        q = self.prev_q + DT * self.prev_w
        w = self.prev_w.copy()
        for j in range(2):
            if np.isfinite(enc[j]) and np.isfinite(enc[j + 2]):
                eq = (enc[j] - self.offset[j] - self.D[j]) / self.scale[j]
                ew = (enc[j + 2] - dD[j]) / self.scale[j]
                q[j] = eq
                w[j] = ew
        q = np.clip(q, -1.49, 1.49)
        w = np.clip(w, -9.9, 9.9)
        self.prev_q = q
        self.prev_w = w

        # Naive decoupled effort estimate (no leak inversion, no unloading L compensation)
        for j in range(2):
            if np.isfinite(emg[j]):
                v_est = (emg[j] - self.emg_rest[j]) / self.emg_gain[j]
                base = 0.35 + 0.65 * min(1.0, abs(w[j]) / 2.0)
                h_raw = np.clip(v_est / base, 0.34, 1.0)
                self.h_est[j] = 0.90 * self.h_est[j] + 0.10 * h_raw
        return np.concatenate([q, w])

    def drive(self, frame, state, nominal):
        if frame["k"] < 300:
            self.prev_c = np.zeros(2)
            return np.clip(nominal, -0.9, 0.9)
        # Myopic effort scaling with no delay lead or braking management
        cmd = self.h_est * nominal
        cmd = np.clip(cmd, nominal - 0.5999, nominal + 0.5999)
        cmd = np.clip(cmd, self.prev_c - 0.3999, self.prev_c + 0.3999)
        cmd = np.clip(cmd, -0.9499, 0.9499)
        self.prev_c = cmd
        return cmd
