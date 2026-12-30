#!/usr/bin/env bash
# Control 4: Strong Competent Classical Baseline (genuinely strong, bug-free solver!)
# - Exact AR(2) banded Kalman smoother on all 10 sources
# - Exact 8-state HMM forward-backward for contact health (h, pi)
# - Per-packet bank timing alignment via multi-channel intact-lead residual minimization
# - Uses intact-probability channel rejection (weights lead[0] by healthy, drops bridged channels instead of decoding lead[2..7])
# - Diagonal per-time-step isotropic variance-matched antithetic draws (ignores spatio-temporal posterior covariance)
set -euo pipefail
python3 - <<'PYEOF'
from pathlib import Path

p = Path("/workspace/circuit.py")
src = p.read_text()
marker = "    # Editable receiver starts here"
prefix = src[: src.index(marker) + len(marker)]

impl = '''
    def restore(self, record):
        import numpy as np
        import scipy.linalg as la

        y = record["y"]
        lead = record["lead"]
        ar = record["ar"]
        sd = record["sd"]
        contact = record["contact"]
        sigma = record["sigma"]
        N = y.shape[0]
        h = float(contact[0])
        pi = contact[1:9]
        inv_s2 = 1.0 / (sigma ** 2)
        log_norm = -0.5 * np.log(2.0 * np.pi * (sigma ** 2))
        valid = ~np.isnan(y)
        y0 = np.where(valid, y, 0.0)
        L0 = lead[0]
        n_packets = N // 32

        D = 10
        u = 2 * D
        ab_prior = np.zeros((2 * D + 1, N * D), dtype=np.float64)
        inv_var = 1.0 / (sd ** 2)
        a0, a1 = ar[:, 0], ar[:, 1]
        diag = inv_var.copy()
        diag[:-1] += (a0 ** 2) * inv_var[1:]
        diag[:-2] += (a1 ** 2) * inv_var[2:]
        ab_prior[u, :] = diag.reshape(-1)
        off1 = -a0 * inv_var[1:]
        off1[:-1] += (a0 * a1) * inv_var[2:]
        ab_prior[u - D, D:] = off1.reshape(-1)
        ab_prior[0, 2 * D :] = (-a1 * inv_var[2:]).reshape(-1)

        def solve_smoother(obs_prec, obs_info):
            ab = ab_prior.copy()
            for i in range(D):
                for j in range(i, D):
                    ab[u + i - j, j::D] += obs_prec[:, i, j]
            cb = la.cholesky_banded(ab, lower=False, overwrite_ab=True, check_finite=False)
            m = la.cho_solve_banded((cb, False), obs_info.reshape(-1), check_finite=False).reshape(N, D)
            return m, cb

        def hmm_fb(log_lik):
            T, C, S = log_lik.shape
            ll_max = np.max(log_lik, axis=2, keepdims=True)
            lik = np.exp(log_lik - ll_max)
            alpha = np.empty((T, C, S), dtype=np.float64)
            a = lik[0] * pi[None, :]
            a /= np.maximum(np.sum(a, axis=1, keepdims=True), 1e-300)
            alpha[0] = a
            one_m_h = 1.0 - h
            h_pi = h * pi[None, :]
            for t in range(1, T):
                a = (one_m_h * alpha[t - 1] + h_pi) * lik[t]
                a /= np.maximum(np.sum(a, axis=1, keepdims=True), 1e-300)
                alpha[t] = a
            beta = np.ones((C, S), dtype=np.float64)
            gamma = np.empty((T, C, S), dtype=np.float64)
            gamma[T - 1] = alpha[T - 1]
            for t in range(T - 2, -1, -1):
                msg = lik[t + 1] * beta
                pi_dot = np.sum(msg * pi[None, :], axis=1, keepdims=True)
                beta = one_m_h * msg + h * pi_dot
                beta /= np.maximum(np.sum(beta, axis=1, keepdims=True), 1e-300)
                g = alpha[t] * beta
                g /= np.maximum(np.sum(g, axis=1, keepdims=True), 1e-300)
                gamma[t] = g
            return gamma

        # Step 1: Initial X from Bank 0 using intact leadfield
        L0_outer = np.einsum("ci,cj->cij", L0, L0) * inv_s2[0]
        L0_scaled = L0 * inv_s2[0]
        obs_prec = np.zeros((N, 10, 10), dtype=np.float64)
        obs_info = np.zeros((N, 10), dtype=np.float64)
        v0 = valid[2 : N - 2, :16].astype(np.float64)
        obs_prec[2 : N - 2] = np.einsum("tc,cij->tij", v0, L0_outer[:16])
        obs_info[2 : N - 2] = np.einsum("tc,tc,ci->ti", v0, y0[2 : N - 2, :16], L0_scaled[:16])
        mean_full, cb = solve_smoother(obs_prec, obs_info)

        offsets = np.zeros((4, n_packets), dtype=np.int64)
        healthy = np.full((N, 64), float(pi[0]), dtype=np.float64)
        t_arr = np.arange(2, N - 2)

        # Step 2: 4-pass alternating alignment + exact HMM contact detection + intact-only Kalman smoother
        for _ in range(4):
            for b in range(1, 4):
                c0, c1 = b * 16, (b + 1) * 16
                Lb = L0[c0:c1]
                for p in range(n_packets):
                    t0 = max(2, p * 32)
                    t1 = min(N - 2, (p + 1) * 32)
                    best_d, best_loss = 0, 1e300
                    for d in (-2, -1, 0, 1, 2):
                        pred = mean_full[t0 + d : t1 + d] @ Lb.T
                        r2 = np.minimum((y0[t0:t1, c0:c1] - pred) ** 2, 4.0 * (sigma[0] ** 2))
                        loss = float(np.sum(np.where(valid[t0:t1, c0:c1], r2, 0.0)))
                        if loss < best_loss:
                            best_loss = loss
                            best_d = d
                    offsets[b, p] = best_d

            log_lik = np.zeros((N, 64, 8), dtype=np.float64)
            for b in range(4):
                c0, c1 = b * 16, (b + 1) * 16
                Lb_all = lead[:, c0:c1, :].reshape(8 * 16, 10)
                tau = t_arr + offsets[b, t_arr // 32]
                pred = (mean_full[tau] @ Lb_all.T).reshape(len(tau), 8, 16).transpose(0, 2, 1)
                err2 = (y0[2 : N - 2, c0:c1, None] - pred) ** 2
                ll = log_norm[None, None, :] - 0.5 * err2 * inv_s2[None, None, :]
                log_lik[2 : N - 2, c0:c1, :] = np.where(valid[2 : N - 2, c0:c1, None], ll, 0.0)
            gamma = hmm_fb(log_lik)
            healthy = gamma[:, :, 0]

            # Intact-only channel rejection (ignores calibrated bridged channels lead[2..7]!)
            obs_prec.fill(0.0)
            obs_info.fill(0.0)
            w_intact = healthy * valid
            for b in range(4):
                c0, c1 = b * 16, (b + 1) * 16
                wb = w_intact[2 : N - 2, c0:c1]
                prec_b = np.einsum("tc,cij->tij", wb, L0_outer[c0:c1])
                info_b = np.einsum("tc,tc,ci->ti", wb, y0[2 : N - 2, c0:c1], L0_scaled[c0:c1])
                tau_arr = t_arr + offsets[b, t_arr // 32]
                np.add.at(obs_prec, tau_arr, prec_b)
                np.add.at(obs_info, tau_arr, info_b)
            mean_full, cb = solve_smoother(obs_prec, obs_info)

        # Marginal diagonal posterior std (ignores temporal/spatial covariance in propagate)
        diag_prec = np.maximum(obs_prec[:, np.arange(8), np.arange(8)] + 1.0 / (sd[:, :8] ** 2), 1e-6)
        marg_std = 1.0 / np.sqrt(diag_prec)

        mean = np.clip(mean_full[:, :8], -32.0, 32.0).astype(np.float64)
        healthy = np.clip(healthy, 0.0, 1.0).astype(np.float64)
        return mean, healthy, {"marg_std": marg_std}

    def propagate(self, record, mean, state):
        import numpy as np
        N = mean.shape[0]
        rng = np.random.default_rng(12345)
        dx = rng.normal(size=(4, N, 8)) * state["marg_std"][None, :, :]
        paths = np.concatenate([mean[None] + dx, mean[None] - dx], axis=0)
        paths = np.clip(paths, -32.0, 32.0)
        paths -= (paths.mean(axis=0, keepdims=True) - mean[None])
        return paths.astype(np.float64)
'''
p.write_text(prefix + impl)
PYEOF
