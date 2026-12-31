#!/usr/bin/env bash
# Control 5: Archived Round-0 Winning Strategy (exact banded AR(2) smoother + 8-state HMM + packet offset inference + exact Cholesky posterior sampling, WITHOUT Round-1 analog front-end g/u/R inference)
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
        inv_sig2 = 1.0 / (sigma ** 2)
        log_norm = -0.5 * np.log(2.0 * np.pi * (sigma ** 2))
        valid = ~np.isnan(y)
        y0 = np.where(valid, y, 0.0)

        L_outer = np.einsum("sci,scj,s->scij", lead, lead, inv_sig2)
        L_scaled = lead * inv_sig2[:, None, None]
        L_outer_cs = np.swapaxes(L_outer, 0, 1)
        L_scaled_cs = np.swapaxes(L_scaled, 0, 1)
        L_flat = lead.reshape(8 * 64, 10)
        L_sym = np.einsum("mi,mj->mij", L_flat, L_flat).reshape(8 * 64, 100)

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

        def cov_blocks(cb, stride=8):
            M = N * D
            rhs = np.zeros((M, stride * D), dtype=np.float64)
            for r in range(stride):
                for d in range(D):
                    rhs[r * D + d :: stride * D, r * D + d] = 1.0
            sol = la.cho_solve_banded((cb, False), rhs, check_finite=False)
            cov = np.zeros((N, D, D), dtype=np.float64)
            for r in range(stride):
                t_idx = np.arange(r, N, stride)
                for d in range(D):
                    cov[t_idx, :, d] = sol[:, r * D + d].reshape(N, D)[t_idx, :]
            return 0.5 * (cov + np.swapaxes(cov, -1, -2))

        def hmm_fb(log_lik):
            T, C, S = log_lik.shape
            ll_max = np.max(log_lik, axis=2, keepdims=True)
            lik = np.exp(log_lik - ll_max)
            alpha = np.empty((T, C, S), dtype=np.float64)
            c_scale = np.empty((T, C), dtype=np.float64)
            a = lik[0] * pi[None, :]
            s0 = np.sum(a, axis=1, keepdims=True)
            a /= np.maximum(s0, 1e-300)
            alpha[0] = a
            c_scale[0] = s0[:, 0]
            one_m_h = 1.0 - h
            h_pi = h * pi[None, :]
            for t in range(1, T):
                pred = one_m_h * alpha[t - 1] + h_pi
                a = pred * lik[t]
                st = np.sum(a, axis=1, keepdims=True)
                a /= np.maximum(st, 1e-300)
                alpha[t] = a
                c_scale[t] = st[:, 0]
            log_Z = np.sum(np.log(np.maximum(c_scale, 1e-300)) + ll_max[:, :, 0], axis=0)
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
            return gamma, log_Z

        n_packets = N // 32
        gamma = np.broadcast_to(pi[None, None, :], (N, 64, 8)).copy()
        offsets = np.zeros((4, n_packets), dtype=np.int64)
        for _ in range(2):
            obs_prec = np.zeros((N, 10, 10), dtype=np.float64)
            obs_info = np.zeros((N, 10), dtype=np.float64)
            wb0 = gamma[2 : N - 2, :16, :] * valid[2 : N - 2, :16, None]
            obs_prec[2 : N - 2] = np.einsum("tcs,csij->tij", wb0, L_outer_cs[:16])
            obs_info[2 : N - 2] = np.einsum("tcs,tc,csi->ti", wb0, y0[2 : N - 2, :16], L_scaled_cs[:16])
            mean_full, cb = solve_smoother(obs_prec, obs_info)
            cblocks = cov_blocks(cb, stride=8)
            L0_flat = lead[:, :16, :].reshape(8 * 16, 10)
            L0_sym = np.einsum("mi,mj->mij", L0_flat, L0_flat).reshape(8 * 16, 100)
            L_len = N - 4
            pred0 = (mean_full[2 : N - 2] @ L0_flat.T).reshape(L_len, 8, 16).transpose(0, 2, 1)
            var0 = (cblocks[2 : N - 2].reshape(L_len, 100) @ L0_sym.T).reshape(L_len, 8, 16).transpose(0, 2, 1)
            ll0 = np.zeros((N, 16, 8), dtype=np.float64)
            ll0[2 : N - 2] = np.where(
                valid[2 : N - 2, :16, None],
                log_norm[None, None, :] - 0.5 * ((y0[2 : N - 2, :16, None] - pred0) ** 2 + var0) * inv_sig2[None, None, :],
                0.0,
            )
            gamma[:, :16, :], _ = hmm_fb(ll0)

        t_arr = np.arange(2, N - 2)
        for _ in range(6):
            ll_5 = []
            for d in (-2, -1, 0, 1, 2):
                tau = t_arr + d
                L_len = len(tau)
                pred = (mean_full[tau] @ L_flat.T).reshape(L_len, 8, 64).transpose(0, 2, 1)
                var_x = (cblocks[tau].reshape(L_len, 100) @ L_sym.T).reshape(L_len, 8, 64).transpose(0, 2, 1)
                err2 = (y0[2 : N - 2, :, None] - pred) ** 2 + var_x
                ll = np.zeros((N, 64, 8), dtype=np.float64)
                ll[2 : N - 2] = np.where(valid[2 : N - 2, :, None], log_norm[None, None, :] - 0.5 * err2 * inv_sig2[None, None, :], 0.0)
                ll_5.append(ll)
            ll_5 = np.stack(ll_5, axis=0)
            ll_b13 = ll_5[:, :, 16:, :].reshape(5, n_packets, 32, 3, 16, 8)
            ll_flat = np.transpose(ll_b13, (2, 0, 1, 3, 4, 5)).reshape(32, -1, 8)
            _, lZ_flat = hmm_fb(ll_flat)
            scores = lZ_flat.reshape(5, n_packets, 3, 16).sum(axis=-1)
            offsets[1:] = np.argmax(scores, axis=0).T - 2

            log_lik = np.empty((N, 64, 8), dtype=np.float64)
            log_lik[:, :16, :] = ll_5[2, :, :16, :]
            for b in range(1, 4):
                c0, c1 = b * 16, (b + 1) * 16
                for p in range(n_packets):
                    d_idx = int(offsets[b, p]) + 2
                    log_lik[p * 32 : (p + 1) * 32, c0:c1, :] = ll_5[d_idx, p * 32 : (p + 1) * 32, c0:c1, :]
            gamma, _ = hmm_fb(log_lik)

            obs_prec = np.zeros((N, 10, 10), dtype=np.float64)
            obs_info = np.zeros((N, 10), dtype=np.float64)
            w_all = gamma * valid[:, :, None]
            for b in range(4):
                c0, c1 = b * 16, (b + 1) * 16
                wb_all = w_all[2 : N - 2, c0:c1, :]
                prec_b = np.einsum("tcs,csij->tij", wb_all, L_outer_cs[c0:c1])
                info_b = np.einsum("tcs,tc,csi->ti", wb_all, y0[2 : N - 2, c0:c1], L_scaled_cs[c0:c1])
                tau_arr = t_arr + offsets[b, t_arr // 32]
                np.add.at(obs_prec, tau_arr, prec_b)
                np.add.at(obs_info, tau_arr, info_b)
            mean_full, cb = solve_smoother(obs_prec, obs_info)
            cblocks = cov_blocks(cb, stride=8)

        mean = np.clip(mean_full[:, :8], -32.0, 32.0).astype(np.float64)
        healthy = np.clip(gamma[:, :, 0], 0.0, 1.0).astype(np.float64)
        return mean, healthy, {"cb": cb, "N": N}

    def propagate(self, record, mean, state):
        import numpy as np
        import scipy.linalg as la
        N = state["N"]
        cb = state["cb"]
        rng = np.random.default_rng(202501)
        z_eps = rng.normal(size=(N * 10, 4))
        dx = la.solve_banded((0, 20), cb, z_eps, check_finite=False)
        dx = dx.T.reshape(4, N, 10)[:, :, :8]
        paths = np.concatenate([mean[None] + dx, mean[None] - dx], axis=0)
        paths = np.clip(paths, -32.0, 32.0)
        paths -= (paths.mean(axis=0, keepdims=True) - mean[None])
        return paths.astype(np.float64)
'''
p.write_text(prefix + impl)
PYEOF
