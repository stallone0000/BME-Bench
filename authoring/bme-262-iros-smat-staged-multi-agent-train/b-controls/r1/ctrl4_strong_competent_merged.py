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
"""Control 4: Strong competent bug-free classical baseline.
- Full SysID on k=0..299 (encoder scale/offset/strap rho+comp, IMU 4-ch, EMG rest/gain/leak/L).
- Proper 4-state per-side [q, w, a, cuff_bias] Kalman filter with Huber residual inflation
  fusing encoder + IMU (never diverges on glitches/dropouts, tracks cuff migration via IMU,
  does NOT model the 6-harmonic gait phase/amplitude/posture-rate/compliance-drift dynamics).
- Full EMG crosstalk inversion + unloading L compensation + robust Huber effort tracker.
- Kinematic rollout of shadow ExoPolicy + motor lead + braking taper + saturation + smoothing.
"""
DT = 0.02


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self.hist = []
        self.enc_scale = np.ones(2)
        self.enc_offset = np.zeros(2)
        self.rho = np.full(2, 0.5)
        self.comp = np.full(2, 0.008)
        self.imu_gq = np.ones(2)
        self.imu_bq = np.zeros(2)
        self.imu_gw = np.ones(2)
        self.imu_bw = np.zeros(2)
        self.emg_rest = np.full(2, 0.06)
        self.emg_gain = np.ones(2)
        self.emg_leak = np.full(2, 0.08)
        self.unload_L = np.full(2, 0.35)

        # Per-side 4-state KF: [q, w, acc, cuff_bias]
        self.F = np.array([
            [1.0, DT, 0.5 * DT * DT, 0.0],
            [0.0, 1.0, DT, 0.0],
            [0.0, 0.0, 0.85, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        self.Q = np.diag([0.002**2, 0.06**2, 8.0**2, 0.003**2])
        self.x_kf = [np.zeros(4), np.zeros(4)]
        self.P_kf = [np.diag([0.02**2, 0.2**2, 5.0**2, 0.005**2]) for _ in range(2)]

        self.D = np.zeros(2)
        self.v_emg = np.zeros(2)
        self.h_est = np.ones(2)
        self.prev_c = np.zeros(2)

    def _calibrate(self):
        op = np.array([s[0] for s in self.hist])
        en = np.array([s[1] for s in self.hist])
        im = np.array([s[2] for s in self.hist])
        em = np.array([s[3] for s in self.hist])
        tau = np.array([s[4] for s in self.hist])
        N = len(op)

        # 1. Encoder + strap SysID
        for j in range(2):
            best_loss = np.inf
            best_p = (1.0, 0.0, 0.008, 0.5)
            for rho in np.linspace(0.30, 0.70, 21):
                s = np.zeros(N)
                for t in range(N):
                    s[t] = (rho * s[t - 1] if t > 0 else 0.0) + (1.0 - rho) * tau[t, j]
                ds = np.zeros(N)
                ds[1:] = (s[1:] - s[:-1]) / DT
                A = np.vstack([
                    np.column_stack([op[:, j], np.ones(N), s]),
                    0.033 * np.column_stack([op[:, j + 2], np.zeros(N), ds]),
                ])
                y = np.concatenate([en[:, j], 0.033 * en[:, j + 2]])
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                err = float(np.sum((A @ coef - y) ** 2))
                if err < best_loss:
                    best_loss = err
                    best_p = (float(coef[0]), float(coef[1]), float(np.clip(coef[2], 0.003, 0.02)), float(rho))
            self.enc_scale[j], self.enc_offset[j], self.comp[j], self.rho[j] = best_p

        # 2. IMU 4-channel SysID
        for j in range(2):
            Aq = np.column_stack([op[:, j], np.ones(N)])
            cq, *_ = np.linalg.lstsq(Aq, im[:, j], rcond=None)
            self.imu_gq[j], self.imu_bq[j] = float(cq[0]), float(cq[1])
            Aw = np.column_stack([op[:, j + 2], np.ones(N)])
            cw, *_ = np.linalg.lstsq(Aw, im[:, j + 2], rcond=None)
            self.imu_gw[j], self.imu_bw[j] = float(cw[0]), float(cw[1])

        # 3. EMG SysID with exact linear filter on excitation & torque
        base_x = 0.35 + 0.65 * np.minimum(1.0, np.abs(op[:, 2:]) / 2.0)
        abs_T = np.abs(tau) / 15.0
        v_base = np.zeros((N, 2))
        v_tau = np.zeros((N, 2))
        for t in range(N):
            v_base[t] = (0.52 * v_base[t - 1] if t > 0 else 0.0) + 0.48 * base_x[t]
            v_tau[t] = (0.52 * v_tau[t - 1] if t > 0 else 0.0) + 0.48 * abs_T[t]
        Dmat = np.column_stack([np.ones(N), v_base, v_tau])
        Pmat = np.linalg.lstsq(Dmat, em, rcond=None)[0]
        self.emg_rest = np.clip(Pmat[0], 0.0, 0.20)
        mix = Pmat[1:3].T
        self.emg_gain = np.clip(np.diag(mix), 0.65, 1.50)
        self.emg_leak = np.clip(np.array([mix[0, 1] / self.emg_gain[0], mix[1, 0] / self.emg_gain[1]]), 0.0, 0.25)
        self.unload_L = np.clip(-np.diag(Pmat[3:5]) / self.emg_gain, 0.22, 0.50)
        self.v_emg = v_base[-1] - self.unload_L * v_tau[-1]

        # Replay strap D
        self.D = np.zeros(2)
        for t in range(N):
            self.D = self.rho * self.D + (1.0 - self.rho) * self.comp * tau[t]

        # Init KF at k=299
        for j in range(2):
            acc0 = (op[-1, j + 2] - op[-2, j + 2]) / DT
            self.x_kf[j] = np.array([op[-1, j], op[-1, j + 2], np.clip(acc0, -30.0, 30.0), 0.0])

    def _kf_update(self, j, H, z, r_std):
        x = self.x_kf[j]
        P = self.P_kf[j]
        innov = z - H @ x
        S = H @ P @ H.T + np.diag(r_std ** 2)
        # Huber-style inflation on large residuals (never completely drops lock)
        nis = np.abs(innov) / np.sqrt(np.diag(S))
        scale = np.maximum(1.0, (nis / 2.6) ** 2)
        R = np.diag((r_std * scale) ** 2)
        K = np.linalg.solve(H @ P @ H.T + R, H @ P).T
        self.x_kf[j] = x + K @ innov
        self.P_kf[j] = 0.5 * ((np.eye(4) - K @ H) @ P + ((np.eye(4) - K @ H) @ P).T)

    def estimate(self, frame):
        k = frame["k"]
        optic = frame["optic"]
        enc = frame["enc"]
        imu = frame["imu"]
        emg = frame["emg"]
        tau = frame["u"] * frame["limit"]

        if optic is not None:
            self.hist.append((optic.copy(), enc.copy(), imu.copy(), emg.copy(), tau.copy()))
            return optic.copy()

        if k == 300:
            self._calibrate()

        D_prev = self.D.copy()
        self.D = self.rho * D_prev + (1.0 - self.rho) * self.comp * tau
        dD = (self.D - D_prev) / DT

        q_out = np.zeros(2)
        w_out = np.zeros(2)
        H_imu = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        H_enc = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])

        for j in range(2):
            self.x_kf[j] = self.F @ self.x_kf[j]
            self.P_kf[j] = self.F @ self.P_kf[j] @ self.F.T + self.Q

            if np.isfinite(imu[j]) and np.isfinite(imu[j + 2]):
                iq = (imu[j] - self.imu_bq[j]) / self.imu_gq[j]
                iw = (imu[j + 2] - self.imu_bw[j]) / self.imu_gw[j]
                self._kf_update(j, H_imu, np.array([iq, iw]), np.array([0.015, 0.112]))

            if np.isfinite(enc[j]) and np.isfinite(enc[j + 2]):
                eq = (enc[j] - self.enc_offset[j] - self.D[j]) / self.enc_scale[j]
                ew = (enc[j + 2] - dD[j]) / self.enc_scale[j]
                self._kf_update(j, H_enc, np.array([eq, ew]), np.array([0.007, 0.19]))

            self.x_kf[j][0] = float(np.clip(self.x_kf[j][0], -1.49, 1.49))
            self.x_kf[j][1] = float(np.clip(self.x_kf[j][1], -9.9, 9.9))
            self.x_kf[j][3] = float(np.clip(self.x_kf[j][3], -0.075, 0.075))
            q_out[j] = self.x_kf[j][0]
            w_out[j] = self.x_kf[j][1]

        # Effort update with crosstalk inversion + unloading + Huber gate
        base = 0.35 + 0.65 * np.minimum(1.0, np.abs(w_out) / 2.0)
        unload = self.unload_L * np.abs(tau) / 15.0
        x_pred = np.maximum(0.03, self.h_est * base - unload)
        self.v_emg = 0.52 * self.v_emg + 0.48 * x_pred
        M = np.array([[self.emg_gain[0], self.emg_gain[0] * self.emg_leak[0]],
                      [self.emg_gain[1] * self.emg_leak[1], self.emg_gain[1]]])
        err = emg - self.emg_rest - M @ self.v_emg
        err = np.where(np.isfinite(err), err, 0.0)
        err *= np.minimum(1.0, (0.14 / (np.abs(err) + 1e-8)) ** 2)
        dv = np.linalg.solve(M, err)
        dh = dv * base / (base * base + 0.16)
        self.h_est = np.clip(self.h_est + 0.25 * dh, 0.34, 1.0)
        self.v_emg = np.clip(self.v_emg + 0.20 * dv, 0.0, 1.5)

        return np.concatenate([q_out, w_out])

    def drive(self, frame, state, nominal):
        self.step(*state)
        if frame["k"] < 300:
            self.prev_c = np.zeros(2)
            return np.clip(nominal, -0.9, 0.9)

        d = frame["d"]
        g = frame["g"]
        obs = np.concatenate([*self._input_history, *self._output_history])
        q_f = np.array([self.x_kf[0][0], self.x_kf[1][0]])
        w_f = np.array([self.x_kf[0][1], self.x_kf[1][1]])
        a_f = np.array([self.x_kf[0][2], self.x_kf[1][2]])

        refs = []
        for _ in range(d + 3):
            q_f = q_f + DT * w_f + 0.5 * DT * DT * a_f
            w_f = w_f + DT * a_f
            a_f = 0.85 * a_f
            z = np.concatenate([q_f, w_f])
            obs = np.r_[obs[:8], z, obs[8:]]
            act_f = self.act(obs).astype(np.float64)
            obs = np.r_[obs[4:12], obs[14:], act_f]
            r_f = np.clip(w_f / 2.0, -1.0, 1.0)
            goal = 0.62 * act_f + 0.38 * r_f
            goal = np.sign(goal) * np.maximum(0.0, np.abs(goal) - 0.34 * np.maximum(0.0, 0.40 - np.sign(goal) * w_f))
            goal = self.h_est * np.clip(goal, -0.78, 0.78)
            refs.append(goal)

        lag = (1.0 - g) / g
        target = refs[d] + (0.72 * lag + 0.24) * (refs[d + 1] - refs[d])
        target = 0.78 * target + 0.22 * refs[d + 2]
        cmd = 0.75 * target + 0.25 * self.prev_c

        lo = np.maximum(self.prev_c - 0.3999, np.maximum(-0.9499, nominal - 0.5999))
        hi = np.minimum(self.prev_c + 0.3999, np.minimum(0.9499, nominal + 0.5999))
        cmd = np.clip(np.clip(cmd, -0.82 * self.h_est, 0.82 * self.h_est), lo, hi)
        self.prev_c = cmd
        return cmd
