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
"""Control 4: Strong Competent Classical Baseline.

Implements a genuinely competent, bug-free classical estimation & control pipeline:
- Stage 1 (k=0..119): exact optical pass-through + joint angle/velocity OLS for (scale, offset).
- Stage 2 (k=120..299): exact optical pass-through + nonlinear grid/LS fit for strap (rho, comp0).
- Stage 3 (k>=300):
  * Per-side 3-state kinematic Kalman filter [q, w, a_hip] with Mahalanobis/Huber outlier
    rejection for paired glitches and prediction-only coasting through NaN dropouts.
  * Online slow EWMA/RLS tracking of compliance drift and angle slip.
  * Shadow ExoPolicy synced to estimated history, rolled forward d+1 ticks via damped
    kinematic extrapolation (q, w, a_hip) to predict future nominal actor output.
  * Classical regularized motor-lag lead compensator with EWMA command smoothing,
    soft saturation attenuation near |u|>0.80, and exact projection onto all hard bounds.

Does NOT model the full closed-loop biomechanical response (I, B, K, interlimb spring,
filtered human opposition beta), does NOT use the 6-harmonic hips.txt gait phase-oscillator,
and does NOT solve a joint multi-objective receding-horizon QP/MPC for the 5 competing losses.
"""
from collections import deque
import numpy as np


class Controller(ExoPolicy):
    def __init__(self):
        super().__init__()
        self._dt = 0.02
        self._s1_qo, self._s1_wo, self._s1_qe, self._s1_we = [], [], [], []
        self._s2_data = []
        self._scale = np.ones(2, dtype=np.float64)
        self._offset = np.zeros(2, dtype=np.float64)
        self._rho = np.full(2, 0.5, dtype=np.float64)
        self._comp = np.full(2, 0.009, dtype=np.float64)
        self._comp0 = np.full(2, 0.009, dtype=np.float64)
        self._slip = np.zeros(2, dtype=np.float64)
        self._def = np.zeros(2, dtype=np.float64)
        self._def_base = np.zeros(2, dtype=np.float64)  # unit-compliance filter state
        self._calibrated_1 = False
        self._calibrated_2 = False

        # Standard constant-acceleration kinematic Kalman filter: x = [q, w, a_hip]
        self._x = np.zeros((2, 3), dtype=np.float64)
        self._P = np.array([np.diag([1e-4, 1e-2, 4.0]), np.diag([1e-4, 1e-2, 4.0])], dtype=np.float64)
        dt = self._dt
        self._F = np.array([
            [1.0, dt, 0.5 * dt * dt],
            [0.0, 1.0, dt],
            [0.0, 0.0, 0.94],
        ], dtype=np.float64)
        self._H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float64)
        self._Q = np.diag([2e-7, 2e-4, 140.0])
        self._R = np.diag([3.0e-5, 2.8e-2])

        # Shadow ExoPolicy history synced with estimates & nominal outputs
        self._in_hist = deque([np.zeros(4, dtype=np.float64)] * 2, maxlen=2)
        self._out_hist = deque([np.zeros(2, dtype=np.float64)] * 3, maxlen=3)
        self._req_queue = deque(maxlen=6)
        self._prev_c = np.zeros(2, dtype=np.float64)
        self._c_filt = np.zeros(2, dtype=np.float64)

    def _fit_stage1(self):
        qo = np.asarray(self._s1_qo, dtype=np.float64)
        wo = np.asarray(self._s1_wo, dtype=np.float64)
        qe = np.asarray(self._s1_qe, dtype=np.float64)
        we = np.asarray(self._s1_we, dtype=np.float64)
        for s in range(2):
            # Joint weighted LS for scale & offset using both q and w channels
            # Weight w by 0.03 (matches sigma_q / sigma_w ~ 0.005 / 0.16)
            wq = 1.0
            ww = 0.032
            A = np.vstack([
                np.column_stack([wq * qo[:, s], np.full(len(qo), wq)]),
                np.column_stack([ww * wo[:, s], np.zeros(len(wo))]),
            ])
            y = np.concatenate([wq * qe[:, s], ww * we[:, s]])
            sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
            self._scale[s] = float(np.clip(sol[0], 0.92, 1.12))
            self._offset[s] = float(np.clip(sol[1], -0.09, 0.09))
        self._calibrated_1 = True

    def _fit_stage2(self):
        taus = np.asarray([x[0] for x in self._s2_data], dtype=np.float64)
        dq = np.asarray([x[1] for x in self._s2_data], dtype=np.float64)
        dw = np.asarray([x[2] for x in self._s2_data], dtype=np.float64)
        dt = self._dt
        for s in range(2):
            best_loss = 1e18
            best_rho, best_comp = 0.5, 0.009
            for rho in np.linspace(0.28, 0.72, 45):
                z = np.zeros(len(taus))
                prev = 0.0
                for i in range(len(taus)):
                    prev = rho * prev + (1.0 - rho) * taus[i, s]
                    z[i] = prev
                dz = np.empty_like(z)
                dz[0] = z[0] / dt
                dz[1:] = (z[1:] - z[:-1]) / dt
                # Weighted least squares matching noise variance ratio
                w_v = (0.005 / 0.16) ** 2
                denom = np.dot(z, z) + w_v * np.dot(dz, dz) + 1e-12
                c_hat = float(np.clip((np.dot(z, dq[:, s]) + w_v * np.dot(dz, dw[:, s])) / denom, 0.004, 0.015))
                loss = np.mean((dq[:, s] - c_hat * z) ** 2 + w_v * (dw[:, s] - c_hat * dz) ** 2)
                if loss < best_loss:
                    best_loss = loss
                    best_rho, best_comp = float(rho), c_hat
            self._rho[s] = best_rho
            self._comp[s] = best_comp
            self._comp0[s] = best_comp

        # Replay exact strap filter state through k=299
        self._def_base = np.zeros(2, dtype=np.float64)
        for i in range(len(taus)):
            self._def_base = self._rho * self._def_base + (1.0 - self._rho) * taus[i]
        self._def = self._comp * self._def_base

        # Initialize KF from last two optical samples
        opt_last = self._s2_data[-1][3]
        opt_prev = self._s2_data[-2][3]
        for s in range(2):
            a_init = (opt_last[s + 2] - opt_prev[s + 2]) / dt
            self._x[s] = np.array([opt_last[s], opt_last[s + 2], np.clip(a_init, -50.0, 50.0)])
            self._P[s] = np.diag([1e-5, 1e-3, 4.0])
        self._calibrated_2 = True

    def estimate(self, frame):
        k = int(frame["k"])
        enc = frame["enc"]
        opt = frame["optic"]
        tau = float(frame["limit"]) * frame["u"]
        dt = self._dt

        if k < 120:
            self._s1_qo.append(opt[:2].copy())
            self._s1_wo.append(opt[2:].copy())
            self._s1_qe.append(enc[:2].copy())
            self._s1_we.append(enc[2:].copy())
            return opt.copy()

        if not self._calibrated_1:
            self._fit_stage1()

        if k < 300:
            dq = enc[:2] - self._scale * opt[:2] - self._offset
            dw = enc[2:] - self._scale * opt[2:]
            self._s2_data.append((tau.copy(), dq, dw, opt.copy()))
            return opt.copy()

        if not self._calibrated_2:
            self._fit_stage2()

        # Strap deformation filter update
        def_base_new = self._rho * self._def_base + (1.0 - self._rho) * tau
        def_new = self._rho * self._def + (1.0 - self._rho) * self._comp * tau
        def_dot = (def_new - self._def) / dt
        d_def_base = (def_base_new - self._def_base) / dt

        est = np.zeros(4, dtype=np.float64)
        for s in range(2):
            # Predict step
            x_pred = self._F @ self._x[s]
            P_pred = self._F @ self._P[s] @ self._F.T + self._Q

            if np.isfinite(enc[s]) and np.isfinite(enc[s + 2]):
                z_q = (enc[s] - self._offset[s] - self._slip[s] - def_new[s]) / self._scale[s]
                z_w = (enc[s + 2] - def_dot[s]) / self._scale[s]
                z = np.array([z_q, z_w], dtype=np.float64)
                innov = z - self._H @ x_pred
                S = self._H @ P_pred @ self._H.T + self._R
                # Mahalanobis outlier gate (reject paired glitches)
                S_inv = np.linalg.inv(S)
                maha2 = float(innov @ S_inv @ innov)
                if maha2 < 18.0:
                    # Standard Kalman update
                    K = P_pred @ self._H.T @ S_inv
                    self._x[s] = x_pred + K @ innov
                    self._P[s] = (np.eye(3) - K @ self._H) @ P_pred
                elif maha2 < 60.0:
                    scale_r = maha2 / 18.0
                    S_rob = self._H @ P_pred @ self._H.T + scale_r * self._R
                    K = P_pred @ self._H.T @ np.linalg.inv(S_rob)
                    self._x[s] = x_pred + K @ innov
                    self._P[s] = (np.eye(3) - K @ self._H) @ P_pred
                else:
                    self._x[s] = x_pred
                    self._P[s] = P_pred
            else:
                # Missing encoder side -> pure prediction coast
                self._x[s] = x_pred
                self._P[s] = P_pred

            est[s] = float(np.clip(self._x[s, 0], -1.49, 1.49))
            est[s + 2] = float(np.clip(self._x[s, 1], -9.99, 9.99))

        self._def_base = def_base_new
        self._def = def_new
        return est

    def drive(self, frame, state, nominal):
        k = int(frame["k"])
        d = int(frame["d"])
        g = float(frame["g"])
        u_curr = frame["u"]

        # Keep shadow actor history synced with the harness actor
        self._in_hist.append(state.copy())
        self._out_hist.append(nominal.copy())

        if k < 300:
            if k == 120:
                self._req_queue.clear()
            return np.clip(nominal, -0.95, 0.95)

        if k == 300:
            self._req_queue.clear()
            self._prev_c = np.zeros(2, dtype=np.float64)
            self._c_filt = np.zeros(2, dtype=np.float64)

        # Roll forward kinematic state & shadow ExoPolicy for H = d + 1 ticks
        H = d + 1
        in_h = deque([x.copy() for x in self._in_hist], maxlen=2)
        out_h = deque([x.copy() for x in self._out_hist], maxlen=3)
        x_sim = self._x.copy()
        a_preds = []
        w_preds = []
        for _ in range(H):
            x_next = np.empty_like(x_sim)
            for s in range(2):
                x_next[s] = self._F @ x_sim[s]
            x_sim = x_next
            st_f = np.array([
                np.clip(x_sim[0, 0], -1.49, 1.49),
                np.clip(x_sim[1, 0], -1.49, 1.49),
                np.clip(x_sim[0, 1], -9.99, 9.99),
                np.clip(x_sim[1, 1], -9.99, 9.99),
            ], dtype=np.float64)
            obs = np.concatenate([*in_h, st_f, *out_h])
            a_f = np.asarray(self.act(obs), dtype=np.float64)
            in_h.append(st_f)
            out_h.append(a_f)
            a_preds.append(a_f)
            w_preds.append(st_f[2:])

        # Predict delivered u at k + d using queued commands
        u_pred = u_curr.copy()
        q_list = list(self._req_queue)
        for step in range(1, d + 1):
            # u[k+step] uses req from k+step-1-d
            idx_from_end = d - step + 1
            if idx_from_end <= len(q_list):
                r_in = q_list[-idx_from_end]
            else:
                r_in = np.zeros(2, dtype=np.float64)
            u_pred = (1.0 - g) * u_pred + g * r_in

        # Target delivered torque at k + d + 1 with soft saturation & braking taper
        a_target = a_preds[-1].copy()
        w_target = w_preds[-1]
        for s in range(2):
            # Soft cap above 0.80
            if abs(a_target[s]) > 0.80:
                a_target[s] = np.sign(a_target[s]) * (0.80 + 0.35 * (abs(a_target[s]) - 0.80))
            # Mild taper near zero velocity to reduce braking
            if a_target[s] * w_target[s] < 0.20 * abs(a_target[s]):
                a_target[s] *= 0.65

        # Regularized 1-step motor inverse: u[k+d+1] = (1-g)*u_pred + g*c[k]
        # Minimize (g*c + (1-g)*u_pred - a_target)^2 + lam*(c - prev_c)^2
        lam = 0.60
        c_opt = (g * (a_target - (1.0 - g) * u_pred) + lam * self._prev_c) / (g * g + lam)

        # Smooth slightly and project onto the exact intersection of all three hard bounds
        c = 0.72 * c_opt + 0.28 * self._prev_c
        lo = np.maximum(-0.95 + 1e-9, np.maximum(nominal - 0.60 + 1e-8, self._prev_c - 0.40 + 1e-9))
        hi = np.minimum(0.95 - 1e-9, np.minimum(nominal + 0.60 - 1e-8, self._prev_c + 0.40 - 1e-9))
        # In the rare event lo > hi (impossible for smooth nominal), prioritize nominal & magnitude
        feasible = lo <= hi
        c = np.where(feasible, np.clip(c, lo, hi), np.clip(c, nominal - 0.60 + 1e-8, nominal + 0.60 - 1e-8))
        c = np.clip(c, -0.95 + 1e-9, 0.95 - 1e-9)

        self._prev_c = c.copy()
        self._req_queue.append(c.copy())
        return c
