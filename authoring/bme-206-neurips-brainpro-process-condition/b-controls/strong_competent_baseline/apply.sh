#!/usr/bin/env bash
# Control 4: strong-competent-baseline
# A genuinely strong, bug-free classical multi-stage solver (exact caliber a strong coding agent builds):
# - Exact adjoint
# - Clean DCT-II high-frequency pilot estimator (orthogonalized against exp(-n/8)) with EWMA tracking + resync jump detection
# - Multi-criteria fault detector (attenuation, bridging, transient, high-frequency noise) + IRLS Huber
# - Crossbar-aware differential operator M_j (including boundary samples t-1, t-2)
# - Decoupled 2-step DC feedback tracker b_hat[c] (with scalar variance) and 2-step mechanical m_hat -> h_hat tracker
# - Exact 180-dim frame MAP smoother over (Z[8,20], r[20]) with AR(2) priors and fractional delay interpolation + seam blending
# Missing: full joint Gaussian covariance coupling across (Z, r, b, h, m) across crossbar switches and missing packets.
cat <<'PY' > /workspace/strong_baseline.py
import numpy as np

_N = 20
_T = np.arange(_N, dtype=np.float64)
_LAG = _T[None, :] - np.arange(3)[:, None]
_PILOT_3 = 22.0 * np.cos(0.5 * np.pi * _LAG) + 18.0 * np.sin(0.8 * np.pi * _LAG)

# Clean DCT-II high-frequency subspace (orthogonalized against direct cable decay exp(-n/8))
_HIGH = np.cos(np.pi / _N * (_T[:, None] + 0.5) * np.arange(8, _N)) / np.sqrt(10.0)
_DECAY = np.exp(-_T / 8.0)
_DECAY_H = _DECAY @ _HIGH
_HIGH = _HIGH - np.outer(_HIGH @ _DECAY_H, _DECAY_H) / (_DECAY_H @ _DECAY_H)
_PROBE = _PILOT_3 @ _HIGH
_PAIR = np.stack((_PROBE[:2], _PROBE[1:]))
_DUAL = np.linalg.pinv(_PAIR)

_Q_WAVE = np.zeros(_N, dtype=np.float64)
_Q_WAVE[:18] = np.sin(np.pi * np.arange(18, dtype=np.float64) / 17.0) ** 2
_DEC_C = _DECAY - np.mean(_DECAY)
_DEC_N2 = float(np.sum(_DEC_C ** 2))


class StrongCompetentBaseline:
    def __init__(self, C):
        self.C = C
        self.tap = np.zeros((C, 3), dtype=np.float64)
        self.tap_var = np.ones(C, dtype=np.float64)
        self.b = np.zeros(C, dtype=np.float64)
        self.b_var = np.full(C, 32.0 ** 2, dtype=np.float64)
        self.h = np.zeros(3, dtype=np.float64)
        self.z_hist = np.zeros((8, 2), dtype=np.float64)
        self.r_hist = np.zeros(2, dtype=np.float64)
        self.y_hist = np.zeros((C, 2), dtype=np.float64)
        self.last_z = None

    def _calibrate_pilot(self, vis_idx, eeg_v, noise):
        y = eeg_v @ _HIGH
        ab = y @ _DUAL
        err = np.sum((y - ab @ _PAIR) ** 2, axis=-1)
        score = err + 2200.0 * np.sum(np.minimum(ab, 0.0) ** 2, axis=2)
        score += 2500.0 * (ab.sum(2) - np.clip(ab.sum(2), 0.65, 1.35)) ** 2
        pick = score.argmin(0)
        row = np.arange(len(vis_idx))
        raw = np.zeros((len(vis_idx), 3), dtype=np.float64)
        raw[row[:, None], pick[:, None] + np.arange(2)] = ab[pick, row]
        raw = np.clip(raw, 0.0, 1.35)
        tot = raw.sum(1)
        raw *= (np.clip(tot, 0.64, 1.36) / np.maximum(tot, 0.01))[:, None]
        chi = score[pick, row] / (9.0 * (noise ** 2 + 0.55))
        quality = 1.0 / (1.0 + (chi / 3.1) ** 6)

        old = self.tap[vis_idx]
        self.tap_var += 0.00016
        p = self.tap_var[vis_idx]
        r = (noise ** 2 + 0.4) / 7000.0
        jump = (np.sum((raw - old) ** 2, axis=1) > 31.0 * (p + r)) | (p > 0.2)
        p = np.where(jump, 1.0, p)
        alpha = p / (p + r)
        tap = old + alpha[:, None] * (raw - old)
        return tap, quality, alpha * r

    def step(self, eeg, visible, fields, dynamics, sigma, front_end):
        neg, fraction, rate, L, P, sd = front_end
        C = self.C
        vis_idx = np.flatnonzero(visible[:, 0])
        noise = sigma[vis_idx]

        tap, quality, tap_var_new = self._calibrate_pilot(vis_idx, eeg[vis_idx], noise)
        gain = tap.sum(1)  # (n_vis,)
        # Demodulate pilot and divide by gain: y_np[k, n] = U_del_nopilot + b + (L@m)*decay
        y_np = (eeg[vis_idx] - tap @ _PILOT_3) / np.maximum(gain[:, None], 0.2)
        tap_u = tap / np.maximum(gain[:, None], 0.2)  # normalized delay weights summing to 1

        # Crossbar matrix M = I - diag(fraction) E_neg
        M = np.eye(C, dtype=np.float64)
        M[np.arange(C), neg] -= fraction
        MA = M @ fields        # (C, 8)
        MP_h = M @ (P @ self.h)  # (C,)

        # Decoupled Step 1: estimate direct mechanical drive m_hat[j] from decay template
        # (does NOT jointly couple m, h, b, Z, r covariances)
        good_q = quality > 0.4
        if np.sum(good_q) >= 3:
            yc = y_np[good_q] - np.mean(y_np[good_q], axis=1, keepdims=True)
            proj_dec = (yc @ _DEC_C) / _DEC_N2
            Lg = L[vis_idx[good_q]]
            lam_m = (np.mean(noise[good_q] ** 2) / _DEC_N2) / (sd ** 2 + 1e-6)
            m_hat = np.linalg.solve(Lg.T @ Lg + lam_m * np.eye(3), Lg.T @ proj_dec)
        else:
            m_hat = np.zeros(3, dtype=np.float64)

        # Build 180-dim AR(2) prior precision for x = [Z(8), r(1)] over n = 0..19
        nv = 9 * _N
        Q_prior = np.zeros((nv, nv), dtype=np.float64)
        rhs_prior = np.zeros(nv, dtype=np.float64)

        for n in range(_N):
            for k in range(8):
                a1, a2, qk = dynamics[0, k, n], dynamics[1, k, n], dynamics[2, k, n]
                inv_v = 1.0 / (qk * qk + 1e-8)
                idx0 = 9 * n + k
                c_vec = [(idx0, 1.0)]
                const = 0.0
                if n >= 1:
                    c_vec.append((9 * (n - 1) + k, -a1))
                else:
                    const += a1 * self.z_hist[k, 1]
                if n >= 2:
                    c_vec.append((9 * (n - 2) + k, -a2))
                elif n == 1:
                    const += a2 * self.z_hist[k, 1]
                else:
                    const += a2 * self.z_hist[k, 0]
                for i1, v1 in c_vec:
                    rhs_prior[i1] += inv_v * v1 * const
                    for i2, v2 in c_vec:
                        Q_prior[i1, i2] += inv_v * v1 * v2

            # Common reference r AR(2)
            inv_vr = 1.0 / (0.85 ** 2)
            idx_r = 9 * n + 8
            c_r = [(idx_r, 1.0)]
            const_r = 0.0
            if n >= 1:
                c_r.append((9 * (n - 1) + 8, -1.85))
            else:
                const_r += 1.85 * self.r_hist[1]
            if n >= 2:
                c_r.append((9 * (n - 2) + 8, 0.855))
            elif n == 1:
                const_r += -0.855 * self.r_hist[1]
            else:
                const_r += -0.855 * self.r_hist[0]
            for i1, v1 in c_r:
                rhs_prior[i1] += inv_vr * v1 * const_r
                for i2, v2 in c_r:
                    Q_prior[i1, i2] += inv_vr * v1 * v2

        # Boundary W_prev at t = -2, -1 using CURRENT crossbar
        W_prev = self.y_hist - fraction[:, None] * self.y_hist[neg] + self.r_hist[None, :]

        # Precompute per-visible-channel H_c and target y_c
        H_list = []
        y_list = []
        for idx_local, c in enumerate(vis_idx):
            row_ma = np.empty(9, dtype=np.float64)
            row_ma[:8] = MA[c]
            row_ma[8] = 1.0
            tu = tap_u[idx_local]
            H_c = np.zeros((_N, nv), dtype=np.float64)
            y_c = y_np[idx_local] - float(L[c] @ m_hat) * _DECAY
            reb_ext = np.zeros(_N + 2, dtype=np.float64)
            reb_ext[2:] = MP_h[c] * _Q_WAVE
            for n in range(_N):
                for lag_k in range(3):
                    wk = tu[lag_k]
                    if wk == 0.0:
                        continue
                    s = n - lag_k
                    if s >= 0:
                        H_c[n, 9 * s : 9 * s + 9] += wk * row_ma
                        y_c[n] -= wk * reb_ext[s + 2]
                    else:
                        y_c[n] -= wk * W_prev[c, s + 2]
            H_list.append(H_c)
            y_list.append(y_c)

        # 2-pass robust solve marginalizing independent scalar b[c] ~ N(self.b[c], self.b_var[c])
        prob = np.ones(len(vis_idx), dtype=np.float64)
        x_sol = np.zeros(nv, dtype=np.float64)
        for it in range(2):
            H_acc = Q_prior.copy()
            b_acc = rhs_prior.copy()
            for idx_local, c in enumerate(vis_idx):
                w_n = (quality[idx_local] * prob[idx_local]) / ((noise[idx_local] / max(gain[idx_local], 0.2)) ** 2)
                if w_n < 1e-8:
                    continue
                H_c = H_list[idx_local]
                r_c = y_list[idx_local] - self.b[c]
                alpha = (_N * w_n * self.b_var[c]) / (1.0 + _N * w_n * self.b_var[c])
                Hm = np.mean(H_c, axis=0)
                rm = float(np.mean(r_c))
                H_acc += w_n * (H_c.T @ H_c - (alpha * _N) * np.outer(Hm, Hm))
                b_acc += w_n * (H_c.T @ r_c - (alpha * _N) * rm * Hm)
            x_sol = np.linalg.solve(H_acc + 1e-6 * np.eye(nv), b_acc)

            if it == 0:
                for idx_local, c in enumerate(vis_idx):
                    pred = H_list[idx_local] @ x_sol
                    res = y_list[idx_local] - pred
                    # Estimate per-channel b_post for residual check
                    b_est = float(np.mean(res))
                    bad = float(np.mean((res - b_est) ** 2)) / ((noise[idx_local] / max(gain[idx_local], 0.2)) ** 2 + 0.25)
                    prob[idx_local] = 1.0 / (1.0 + (bad / 3.7) ** 5)

        good = (quality * prob) > 0.7
        self.tap_var[vis_idx[good]] = tap_var_new[good]
        self.tap[vis_idx[good]] = tap[good]

        Z_hat = np.clip(x_sol.reshape(_N, 9)[:, :8].T, -950.0, 950.0)
        r_hat = x_sol.reshape(_N, 9)[:, 8]

        # Reconstruct Y_hat and W_hat
        Y_hat = fields @ Z_hat + np.outer(P @ self.h, _Q_WAVE)
        W_hat = Y_hat - fraction[:, None] * Y_hat[neg] + r_hat[None, :]

        # Refine decoupled m_hat after subtracting W_hat
        if np.sum(good) >= 3:
            res_m = []
            L_m = []
            for idx_local, c in enumerate(vis_idx):
                if not good[idx_local]:
                    continue
                pred = H_list[idx_local] @ x_sol
                diff = y_np[idx_local] - pred
                # Also remove delayed rebound from y_np (already subtracted in y_list, add back L@m_hat)
                diff = (y_list[idx_local] + float(L[c] @ m_hat) * _DECAY) - pred
                diff_c = diff - np.mean(diff)
                res_m.append(float(diff_c @ _DEC_C) / _DEC_N2)
                L_m.append(L[c])
            Lm = np.asarray(L_m)
            lam_m = (np.mean(noise[good] ** 2) / _DEC_N2) / (sd ** 2 + 1e-6)
            m_hat = np.linalg.solve(Lm.T @ Lm + lam_m * np.eye(3), Lm.T @ np.asarray(res_m))

        # Scalar Kalman update of b[c] on good visible lanes (no cross-channel or b-Z covariance!)
        for idx_local, c in enumerate(vis_idx):
            if not good[idx_local]:
                continue
            pred = H_list[idx_local] @ x_sol
            b_obs = float(np.mean(y_list[idx_local] - pred))
            obs_v = ((noise[idx_local] / max(gain[idx_local], 0.2)) ** 2) / _N + 0.5
            k_g = self.b_var[c] / (self.b_var[c] + obs_v)
            self.b[c] = self.b[c] + k_g * (b_obs - self.b[c])
            self.b_var[c] = (1.0 - k_g) * self.b_var[c]

        # Propagate DC feedback on ALL lanes + h[j+1] = 0.48 h[j] + m_hat
        self.b = (1.0 - rate) * self.b - rate * np.mean(W_hat, axis=1)
        self.b_var = ((1.0 - rate) ** 2) * self.b_var + 0.79 ** 2 + (rate ** 2) * 1.5
        self.h = 0.48 * self.h + m_hat

        self.z_hist = Z_hat[:, -2:].copy()
        self.r_hist = r_hat[-2:].copy()
        self.y_hist = Y_hat[:, -2:].copy()

        # Seam smoothing using last committed sample
        block = Z_hat.copy()
        if self.last_z is not None:
            # Blend tiny boundary mismatch gently
            block += 0.25 * (self.last_z - Z_hat[:, 0])[:, None] * np.exp(-_T / 3.0)
        self.last_z = block[:, -1].copy()
        return np.clip(block, -950.0, 950.0).astype(np.float64, copy=False)
PY

python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/spatial.py")
prefix = p.read_bytes().split(b"    # Extension point\n")[0] + b"    # Extension point\n"
body = b'''    def adjoint(self, channel_idx, region_idx):
        ch = channel_idx.detach().cpu().numpy().astype(np.int64)
        reg = region_idx.detach().cpu().numpy().astype(np.int64)
        wf = self.fine_grade_spatial_filters.detach().cpu().numpy().astype(np.float64)
        wc = self.coarse_grade_spatial_filters.detach().cpu().numpy().astype(np.float64)
        out = wf[ch - 1].copy()
        nz = reg != 0
        if np.any(nz):
            uniq, inv, cnt = np.unique(reg[nz], return_inverse=True, return_counts=True)
            out[nz] += wc[uniq[inv] - 1] / cnt[inv, None]
        return out

    def recover(self, eeg, visible, fields, dynamics, sigma):
        import strong_baseline
        if not hasattr(self, "_sb_solver"):
            self._sb_solver = strong_baseline.StrongCompetentBaseline(eeg.shape[0])
        return self._sb_solver.step(eeg, visible, fields, dynamics, sigma, self.front_end)
'''
p.write_bytes(prefix + body)
PY
