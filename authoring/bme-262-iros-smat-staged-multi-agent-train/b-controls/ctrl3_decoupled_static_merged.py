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
"""Control 3: Decoupled static calibration, no drift/glitch handling, no motor delay compensation."""
import numpy as np


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self._q_opt_1 = []
        self._w_opt_1 = []
        self._q_enc_1 = []
        self._w_enc_1 = []
        self._stage2 = []
        self._scale = np.ones(2, dtype=np.float64)
        self._offset = np.zeros(2, dtype=np.float64)
        self._rho = np.full(2, 0.5, dtype=np.float64)
        self._comp = np.full(2, 0.009, dtype=np.float64)
        self._def = np.zeros(2, dtype=np.float64)
        self._last_est = np.zeros(4, dtype=np.float64)
        self._prev_c = np.zeros(2, dtype=np.float64)
        self._calibrated_1 = False
        self._calibrated_2 = False

    def _fit_stage1(self):
        qo = np.array(self._q_opt_1)
        wo = np.array(self._w_opt_1)
        qe = np.array(self._q_enc_1)
        we = np.array(self._w_enc_1)
        for s in range(2):
            A = np.column_stack([qo[:, s], np.ones(len(qo))])
            sol, _, _, _ = np.linalg.lstsq(A, qe[:, s], rcond=None)
            self._scale[s] = float(np.clip(sol[0], 0.90, 1.15))
            self._offset[s] = float(np.clip(sol[1], -0.10, 0.10))
        self._calibrated_1 = True

    def _fit_stage2(self):
        # Grid search rho & linear fit comp on stage 2
        taus = np.array([x[0] for x in self._stage2])
        dq = np.array([x[1] for x in self._stage2])  # q_enc - scale*q_opt - offset
        dw = np.array([x[2] for x in self._stage2])  # w_enc - scale*w_opt
        for s in range(2):
            best_loss = 1e18
            best_rho, best_comp = 0.5, 0.009
            for rho in np.linspace(0.30, 0.70, 21):
                z = np.zeros(len(taus))
                prev = 0.0
                for i in range(len(taus)):
                    prev = rho * prev + (1.0 - rho) * taus[i, s]
                    z[i] = prev
                dz = np.empty_like(z)
                dz[0] = z[0] / 0.02
                dz[1:] = (z[1:] - z[:-1]) / 0.02
                denom = np.dot(z, z) + 0.01 * np.dot(dz, dz) + 1e-12
                c_hat = float(np.clip((np.dot(z, dq[:, s]) + 0.01 * np.dot(dz, dw[:, s])) / denom, 0.004, 0.015))
                loss = np.mean((dq[:, s] - c_hat * z) ** 2 + 0.01 * (dw[:, s] - c_hat * dz) ** 2)
                if loss < best_loss:
                    best_loss = loss
                    best_rho, best_comp = float(rho), c_hat
            self._rho[s] = best_rho
            self._comp[s] = best_comp
        # Replay exact strap state at end of k=299
        self._def = np.zeros(2, dtype=np.float64)
        for i in range(len(taus)):
            self._def = self._rho * self._def + (1.0 - self._rho) * self._comp * taus[i]
        self._calibrated_2 = True

    def estimate(self, frame):
        k = int(frame["k"])
        enc = frame["enc"]
        opt = frame["optic"]
        tau = float(frame["limit"]) * frame["u"]

        if k < 120:
            self._q_opt_1.append(opt[:2].copy())
            self._w_opt_1.append(opt[2:].copy())
            self._q_enc_1.append(enc[:2].copy())
            self._w_enc_1.append(enc[2:].copy())
            self._last_est = opt.copy()
            return opt.copy()

        if not self._calibrated_1:
            self._fit_stage1()

        if k < 300:
            dq = enc[:2] - self._scale * opt[:2] - self._offset
            dw = enc[2:] - self._scale * opt[2:]
            self._stage2.append((tau.copy(), dq, dw))
            self._last_est = opt.copy()
            return opt.copy()

        if not self._calibrated_2:
            self._fit_stage2()

        # Static strap update (no compliance drift or slip tracking)
        def_new = self._rho * self._def + (1.0 - self._rho) * self._comp * tau
        def_dot = (def_new - self._def) / 0.02
        self._def = def_new

        est = self._last_est.copy()
        for s in range(2):
            if np.isfinite(enc[s]) and np.isfinite(enc[s + 2]):
                est[s] = (enc[s] - self._offset[s] - self._def[s]) / self._scale[s]
                est[s + 2] = (enc[s + 2] - def_dot[s]) / self._scale[s]
            else:
                # Naive hold with simple Euler angle step
                est[s] = est[s] + 0.02 * est[s + 2]
        est[:2] = np.clip(est[:2], -1.49, 1.49)
        est[2:] = np.clip(est[2:], -9.99, 9.99)
        self._last_est = est.copy()
        return est

    def drive(self, frame, state, nominal):
        k = int(frame["k"])
        # No motor delay compensation: pass nominal straight through with hard-bound safety
        c = np.clip(nominal, -0.95, 0.95)
        if k >= 300:
            prev = np.zeros(2) if k == 300 else self._prev_c
            c = np.clip(c, prev - 0.40 + 1e-9, prev + 0.40 - 1e-9)
            self._prev_c = c.copy()
        return c
