#!/usr/bin/env bash
# Control 5: Strong competent Round-2 baseline (2-path reference switching, packet offset+gain,
# AR(1) motion smoother, exact contact HMM, exact AR(2) Kalman smoother + Durbin-Koopman 8 paths,
# omitting beta[c]*d[s] impedance-pickup coupling)
set -euo pipefail
sed -i '/    # Editable receiver starts here/q' /workspace/circuit.py
cat <<'PY' > /workspace/strong_helper.py
import numpy as np

def _run_hmm_fb(log_lik, h, pi):
    N = log_lik.shape[0]
    alpha = np.zeros_like(log_lik)
    m = np.max(log_lik[0], axis=-1, keepdims=True)
    a = pi[None, :] * np.exp(log_lik[0] - m)
    a /= a.sum(axis=-1, keepdims=True)
    alpha[0] = a
    for t in range(1, N):
        pred_a = (1.0 - h) * alpha[t - 1] + h * pi[None, :]
        m = np.max(log_lik[t], axis=-1, keepdims=True)
        a = pred_a * np.exp(log_lik[t] - m)
        a /= a.sum(axis=-1, keepdims=True)
        alpha[t] = a
    gamma = np.zeros_like(log_lik)
    beta_msg = np.ones((log_lik.shape[1], 8), dtype=np.float64)
    gamma[N - 1] = alpha[N - 1]
    for t in range(N - 2, -1, -1):
        m = np.max(log_lik[t + 1], axis=-1, keepdims=True)
        w = beta_msg * np.exp(log_lik[t + 1] - m)
        s_pi = np.sum(w * pi[None, :], axis=-1, keepdims=True)
        beta_msg = (1.0 - h) * w + h * s_pi
        beta_msg /= (beta_msg.sum(axis=-1, keepdims=True) + 1e-300)
        g_t = alpha[t] * beta_msg
        g_t /= g_t.sum(axis=-1, keepdims=True)
        gamma[t] = g_t
    return gamma

def _kalman_smooth_and_sample(J_obs, h_obs, ar, sd, n_samples=8, seed=12345):
    N = len(sd)
    F = np.zeros((20, 20), dtype=np.float64)
    for d in range(10):
        F[d, d] = ar[d, 0]
        F[d, 10 + d] = ar[d, 1]
        F[10 + d, d] = 1.0
    I10 = np.eye(10)
    I20_eps = np.eye(20) * 1e-12
    m_f = np.zeros((N, 20), dtype=np.float64)
    P_f = np.zeros((N, 20, 20), dtype=np.float64)
    m_p = np.zeros((N, 20), dtype=np.float64)
    P_p = np.zeros((N, 20, 20), dtype=np.float64)
    K_list = [None] * N
    for t in range(N):
        if t == 0:
            mp = np.zeros(20)
            Pp = np.zeros((20, 20))
            Pp[:10, :10] = np.diag(sd[0] ** 2)
            Pp[10:, 10:] = np.eye(10) * 1e-12
        else:
            mp = F @ m_f[t - 1]
            Pp = F @ P_f[t - 1] @ F.T
            Pp[:10, :10] += np.diag(sd[t] ** 2)
        m_p[t] = mp
        P_p[t] = Pp
        J = J_obs[t]
        K = np.linalg.solve(I10 + Pp[:10, :10] @ J, Pp[:, :10].T).T
        K_list[t] = K
        m_f[t] = mp + K @ (h_obs[t] - J @ mp[:10])
        Pf = Pp - K @ J @ Pp[:10, :]
        P_f[t] = 0.5 * (Pf + Pf.T)
    m_s = np.zeros((N, 20), dtype=np.float64)
    P_s = np.zeros((N, 10, 10), dtype=np.float64)
    m_s[N - 1] = m_f[N - 1]
    P_cur = P_f[N - 1].copy()
    P_s[N - 1] = P_cur[:10, :10]
    G_list = [None] * (N - 1)
    for t in range(N - 2, -1, -1):
        G = np.linalg.solve(P_p[t + 1] + I20_eps, F @ P_f[t]).T
        G_list[t] = G
        m_s[t] = m_f[t] + G @ (m_s[t + 1] - m_p[t + 1])
        P_cur = P_f[t] + G @ (P_cur - P_p[t + 1]) @ G.T
        P_cur = 0.5 * (P_cur + P_cur.T)
        P_s[t] = P_cur[:10, :10]
    X_hat = m_s[:, :10].copy()
    if n_samples == 0:
        return X_hat, P_s, None
    rng_s = np.random.default_rng(seed)
    paths = np.zeros((n_samples, N, 8), dtype=np.float64)
    eig_J = []
    for t in range(N):
        vals, vecs = np.linalg.eigh(J_obs[t])
        eig_J.append((np.sqrt(np.maximum(vals, 0.0)), vecs))
    for k in range(n_samples):
        Xs = np.zeros((N, 10))
        eps_k = rng_s.standard_normal((N, 10))
        for t in range(N):
            v = sd[t] * eps_k[t]
            if t >= 1:
                v += ar[:, 0] * Xs[t - 1]
            if t >= 2:
                v += ar[:, 1] * Xs[t - 2]
            Xs[t] = v
        hs = np.zeros((N, 10))
        for t in range(N):
            sv, vecs = eig_J[t]
            hs[t] = J_obs[t] @ Xs[t] + vecs @ (sv * rng_s.standard_normal(10))
        mf = np.zeros((N, 20))
        mp_k = np.zeros((N, 20))
        for t in range(N):
            mp = np.zeros(20) if t == 0 else F @ mf[t - 1]
            mp_k[t] = mp
            mf[t] = mp + K_list[t] @ (hs[t] - J_obs[t] @ mp[:10])
        ms = np.zeros((N, 20))
        ms[N - 1] = mf[N - 1]
        for t in range(N - 2, -1, -1):
            ms[t] = mf[t] + G_list[t] @ (ms[t + 1] - mp_k[t + 1])
        paths[k] = (m_s[:, :10] + (Xs - ms[:, :10]))[:, :8]
    return X_hat, P_s, paths

def solve_strong_no_beta(record):
    y = record["y"]
    lead = record["lead"]
    ar = record["ar"]
    sd = record["sd"]
    contact = record["contact"]
    sigma = record["sigma"]
    N = len(y)
    n_packets = N // 32
    h, pi = contact[0], contact[1:]
    obs = np.isfinite(y)
    y_zero = np.where(obs, y, 0.0)
    j_idx = np.arange(N) // 32
    gain_levels = np.array([0.62, 1.0, 1.46], dtype=np.float64)

    x_var = np.zeros((N, 10), dtype=np.float64)
    for d in range(10):
        a1, a2 = ar[d]
        v0 = v1 = c01 = 0.0
        for t in range(N):
            vn = a1 * a1 * v0 + a2 * a2 * v1 + 2 * a1 * a2 * c01 + sd[t, d] ** 2
            c01 = a1 * v0 + a2 * c01
            v1, v0 = v0, vn
            x_var[t, d] = v0

    L_avg = np.einsum("s,scd->cd", pi, lead)
    L2_avg = np.einsum("s,scd->cd", pi, lead ** 2)
    ve_var = x_var @ L2_avg.T + float(np.sum(pi * (sigma ** 2)))

    u = np.ones((2, 64), dtype=np.float64)
    path = np.zeros((n_packets, 4), dtype=np.int64)
    R = np.zeros((N, 4), dtype=np.float64)
    R_var = np.full((N, 4), 0.15, dtype=np.float64)
    g = np.ones((n_packets, 4), dtype=np.float64)
    offsets = np.zeros((n_packets, 4), dtype=np.int64)

    for b in range(4):
        c0, c1 = 16 * b, 16 * (b + 1)
        ob = obs[:, c0:c1]
        vecs = np.ones((n_packets, 16), dtype=np.float64)
        valid_p = np.zeros(n_packets, dtype=bool)
        for j in range(n_packets):
            t0, t1 = 32 * j, 32 * (j + 1)
            oj = ob[t0:t1]
            yj = y_zero[t0:t1, c0:c1]
            v = np.ones(16, dtype=np.float64)
            for _ in range(6):
                den_r = np.sum(oj * (v[None, :] ** 2), axis=1)
                rj = np.where(den_r > 1e-4, np.sum(oj * yj * v[None, :], axis=1) / np.maximum(den_r, 1e-4), 0.0)
                den_v = np.sum(oj * (rj[:, None] ** 2), axis=0)
                good = den_v > 1e-2
                if np.sum(good) < 8:
                    break
                v_new = v.copy()
                v_new[good] = np.sum(oj[:, good] * yj[:, good] * rj[:, None], axis=0) / den_v[good]
                mv = np.mean(v_new[good])
                if abs(mv) < 0.15:
                    break
                v = np.clip(v_new / mv, 0.25, 1.85)
            if np.sum(np.sum(oj, axis=0) >= 4) >= 8:
                vecs[j] = v - np.mean(v) + 1.0
                valid_p[j] = True
        if np.sum(valid_p) >= 2:
            vp = vecs[valid_p]
            dists = np.sum((vp[:, None, :] - vp[None, :, :]) ** 2, axis=-1)
            i0, i1 = np.unravel_index(np.argmax(dists), dists.shape)
            cA, cB = vp[i0].copy(), vp[i1].copy()
            for _ in range(15):
                dA = np.sum((vecs - cA[None, :]) ** 2, axis=-1)
                dB = np.sum((vecs - cB[None, :]) ** 2, axis=-1)
                assign = (dB < dA).astype(np.int64)
                if np.any((assign == 0) & valid_p):
                    cA = np.median(vecs[(assign == 0) & valid_p], axis=0)
                    cA = cA - np.mean(cA) + 1.0
                if np.any((assign == 1) & valid_p):
                    cB = np.median(vecs[(assign == 1) & valid_p], axis=0)
                    cB = cB - np.mean(cB) + 1.0
            u[0, c0:c1] = np.clip(cA, 0.4, 1.6); u[0, c0:c1] -= np.mean(u[0, c0:c1]) - 1.0
            u[1, c0:c1] = np.clip(cB, 0.4, 1.6); u[1, c0:c1] -= np.mean(u[1, c0:c1]) - 1.0
            path[:, b] = assign
        for j in range(n_packets):
            t0, t1 = 32 * j, 32 * (j + 1)
            uj = u[path[j, b], c0:c1]
            oj = ob[t0:t1]; yj = y_zero[t0:t1, c0:c1]
            den = np.sum(oj * (uj[None, :] ** 2), axis=1)
            rj = np.where(den > 1e-4, np.sum(oj * yj * uj[None, :], axis=1) / np.maximum(den, 1e-4), 0.0)
            R[t0:t1, b] = rj
            res_j = (yj - rj[:, None] * uj[None, :]) * oj
            n_row_obs = np.sum(oj, axis=1)
            valid_r = n_row_obs >= 4
            if np.any(valid_r):
                obs_var = np.sum(res_j[valid_r] ** 2)
                exp_var = np.sum(ve_var[t0:t1, c0:c1][valid_r] * oj[valid_r] * ((n_row_obs[valid_r] - 1.0) / n_row_obs[valid_r])[:, None])
                g_est = np.sqrt(max(obs_var, 0.1 * exp_var) / max(exp_var, 1e-6))
                g[j, b] = gain_levels[np.argmin(np.abs(gain_levels - g_est))]

    LL_banks = [np.einsum("sci,scj->scij", lead[:, 16*b:16*(b+1), :], lead[:, 16*b:16*(b+1), :]) for b in range(4)]
    gamma = np.tile(pi, (N, 64, 1))

    def build_info(banks):
        J_obs = np.zeros((N, 10, 10), dtype=np.float64)
        h_obs = np.zeros((N, 10), dtype=np.float64)
        for b in banks:
            c0, c1 = 16 * b, 16 * (b + 1)
            src_t = np.clip(np.arange(N) + offsets[j_idx, b], 0, N - 1)
            gb_t = g[j_idx, b]
            u_t = u[path[j_idx, b], c0:c1]
            gam_b = gamma[:, c0:c1, :] * obs[:, c0:c1, None]
            w_J = gam_b / (sigma[None, None, :] ** 2)
            y_adj = (y_zero[:, c0:c1, None] - u_t[:, :, None] * R[:, b][:, None, None]) / gb_t[:, None, None]
            J_b = np.einsum("tcs,scij->tij", w_J, LL_banks[b])
            h_b = np.einsum("tcs,sci->ti", w_J * y_adj, lead[:, c0:c1, :])
            np.add.at(J_obs, src_t, J_b)
            np.add.at(h_obs, src_t, h_b)
        return J_obs, h_obs

    J0, h0 = build_info([0])
    X_hat, _, _ = _kalman_smooth_and_sample(J0, h0, ar, sd, n_samples=0)
    for b in (1, 2, 3):
        c0, c1 = 16 * b, 16 * (b + 1)
        Lb_avg = L_avg[c0:c1]
        for j in range(n_packets):
            ts = np.arange(32 * j, 32 * (j + 1))
            ts = ts[(ts >= 2) & (ts < N - 2)]
            if len(ts) == 0:
                continue
            oj = obs[ts, c0:c1]
            yj = y_zero[ts, c0:c1] - u[path[j, b], c0:c1][None, :] * R[ts, b][:, None]
            best_s, best_off = -1e30, 0
            for off in (-2, -1, 0, 1, 2):
                Vp = X_hat[ts + off] @ Lb_avg.T
                sc = np.sum(oj * yj * Vp) / (np.sqrt(np.sum(oj * (Vp ** 2))) + 1e-6)
                if sc > best_s:
                    best_s, best_off = sc, off
            offsets[j, b] = best_off

    for outer in range(3):
        J_obs, h_obs = build_info([0, 1, 2, 3])
        X_hat, P_s, _ = _kalman_smooth_and_sample(J_obs, h_obs, ar, sd, n_samples=0)
        diag_Ps = np.diagonal(P_s, axis1=1, axis2=2)
        sl_in = slice(min(64, N // 4), max(N - 64, 3 * N // 4))
        emp_var = np.mean((X_hat[sl_in] ** 2 + diag_Ps[sl_in]) / np.maximum(x_var[sl_in], 1e-6))
        scale_fix = float(np.clip(1.0 / np.sqrt(max(emp_var, 0.25)), 0.5, 2.0))
        if outer < 2:
            X_hat = X_hat * scale_fix
            P_s = P_s * (scale_fix ** 2)

        for b in range(4):
            c0, c1 = 16 * b, 16 * (b + 1)
            L_b = lead[:, c0:c1, :]
            off_cands = [0] if b == 0 else [-2, -1, 0, 1, 2]
            for j in range(n_packets):
                ts = np.arange(32 * j, 32 * (j + 1))
                ts = ts[(ts >= 2) & (ts < N - 2)]
                if len(ts) == 0:
                    continue
                ob_j = obs[ts, c0:c1]
                y_j = y_zero[ts, c0:c1]
                gam_j = gamma[ts, c0:c1, :] * ob_j[:, :, None]
                log_gam_j = np.log(np.maximum(gamma[ts, c0:c1, :], 1e-12))
                w_base = gam_j / (sigma[None, None, :] ** 2)
                best_ll = -1e30
                best_cfg = (offsets[j, b], g[j, b], path[j, b])
                for r in (0, 1):
                    coeff = u[r, c0:c1][None, :, None]
                    den_R = np.sum(w_base * (coeff ** 2), axis=(1, 2)) + 1e-6
                    var_pick = (coeff ** 2) * R_var[ts, b][:, None, None] + 0.002 * (R[ts, b][:, None, None] ** 2)
                    for off in off_cands:
                        src_j = ts + off
                        V_all = np.einsum("scd,td->tcs", L_b, X_hat[src_j])
                        v_var = np.einsum("sci,tij,scj->tcs", L_b, P_s[src_j], L_b)
                        eff_var0 = sigma[None, None, :] ** 2 + v_var
                        cV = np.sum(w_base * coeff * V_all, axis=(1, 2)) / den_R
                        cy = np.sum(w_base * coeff * y_j[:, :, None], axis=(1, 2)) / den_R
                        V_p = V_all - coeff * cV[:, None, None]
                        y_p = y_j[:, :, None] - coeff * cy[:, None, None]
                        g_unc = np.sum(w_base * V_p * y_p) / (np.sum(w_base * (V_p ** 2 + v_var)) + 1e-6)
                        for g0 in gain_levels:
                            g_cand = float(np.clip(g_unc, 0.98 * g0, 1.02 * g0))
                            err = y_p - g_cand * V_p
                            var_s = (g_cand ** 2) * eff_var0 + var_pick
                            ll_s = log_gam_j - 0.5 * (np.log(var_s) + (err ** 2) / var_s)
                            m_s = np.max(ll_s, axis=-1)
                            lse = m_s + np.log(np.sum(np.exp(ll_s - m_s[:, :, None]), axis=-1))
                            ll = float(np.sum(lse[ob_j]))
                            if ll > best_ll:
                                best_ll = ll
                                best_cfg = (off, g_cand, r)
                offsets[j, b], g[j, b], path[j, b] = best_cfg

            src_t = np.clip(np.arange(N) + offsets[j_idx, b], 0, N - 1)
            gb_t = g[j_idx, b]; pb_t = path[j_idx, b]
            V_all = np.einsum("scd,td->tcs", L_b, X_hat[src_t])
            gam_b = gamma[:, c0:c1, :] * obs[:, c0:c1, None]
            w_b = gam_b / ((gb_t[:, None] * sigma[None, :]) ** 2)[:, None, :]
            coeff = u[pb_t, c0:c1][:, :, None]
            res = y_zero[:, c0:c1, None] - gb_t[:, None, None] * V_all
            J_R = np.sum(w_b * (coeff ** 2), axis=(1, 2))
            h_R = np.sum(w_b * coeff * res, axis=(1, 2))
            R_raw = np.where(J_R > 1e-4, h_R / np.maximum(J_R, 1e-4), 0.0)
            rho_est = float(np.clip(np.sum(R_raw[3:-3] * R_raw[2:-4]) / (np.sum(R_raw[2:-4] ** 2) + 1e-6), 0.1, 0.95))
            blk_var = np.array([max(np.mean(R_raw[128*m:128*(m+1)] ** 2), 9.0) for m in range(N // 128)])
            sig_t = np.repeat(np.sqrt(blk_var), 128)
            m_zf = np.zeros(N); p_zf = np.zeros(N); m_zp = np.zeros(N); p_zp = np.zeros(N)
            q_z = 1.0 - rho_est ** 2
            for t in range(N):
                mp, pp = (0.0, 1.0) if t == 0 else (rho_est * m_zf[t - 1], (rho_est ** 2) * p_zf[t - 1] + q_z)
                m_zp[t], p_zp[t] = mp, pp
                jt = J_R[t] * (sig_t[t] ** 2); ht = h_R[t] * sig_t[t]
                p_zf[t] = pp / (1.0 + pp * jt)
                m_zf[t] = mp + p_zf[t] * (ht - jt * mp)
            m_zs = np.zeros(N); p_zs = np.zeros(N)
            m_zs[N - 1] = m_zf[N - 1]; p_zs[N - 1] = p_zf[N - 1]
            for t in range(N - 2, -1, -1):
                G = p_zf[t] * rho_est / (p_zp[t + 1] + 1e-12)
                m_zs[t] = m_zf[t] + G * (m_zs[t + 1] - m_zp[t + 1])
                p_zs[t] = p_zf[t] + (G ** 2) * (p_zs[t + 1] - p_zp[t + 1])
            R[:, b] = sig_t * m_zs
            R_var[:, b] = np.maximum((sig_t ** 2) * p_zs, 1e-6)
            Rt = R[:, b]
            for c_loc in range(16):
                c = c0 + c_loc
                wc = w_b[:, c_loc, :]; resc = res[:, c_loc, :]
                for r_idx in (0, 1):
                    ind = (pb_t == r_idx).astype(np.float64)[:, None] * Rt[:, None]
                    den = np.sum(wc * (ind ** 2)) + 1e-2
                    num = np.sum(wc * ind * resc) + 1e-2
                    u[r_idx, c] = np.clip(num / den, 0.35, 1.65)
            for r_idx in (0, 1):
                u[r_idx, c0:c1] -= np.mean(u[r_idx, c0:c1]) - 1.0

        log_lik = np.zeros((N, 64, 8), dtype=np.float64)
        for b in range(4):
            c0, c1 = 16 * b, 16 * (b + 1)
            L_b = lead[:, c0:c1, :]
            src_t = np.clip(np.arange(N) + offsets[j_idx, b], 0, N - 1)
            gb_t = g[j_idx, b]; pb_t = path[j_idx, b]
            V_all = np.einsum("scd,td->tcs", L_b, X_hat[src_t])
            v_var = np.einsum("sci,tij,scj->tcs", L_b, P_s[src_t], L_b)
            pickup = u[pb_t, c0:c1][:, :, None] * R[:, b][:, None, None]
            pred = gb_t[:, None, None] * V_all + pickup
            var = (gb_t[:, None, None] ** 2) * (sigma[None, None, :] ** 2 + v_var)
            ll = -0.5 * (np.log(var) + ((y_zero[:, c0:c1, None] - pred) ** 2) / var)
            ll[~obs[:, c0:c1]] = 0.0
            log_lik[:, c0:c1, :] = ll
        gamma = _run_hmm_fb(log_lik, h, pi)

    J_obs, h_obs = build_info([0, 1, 2, 3])
    X_hat, _, _ = _kalman_smooth_and_sample(J_obs, h_obs, ar, sd, n_samples=0)
    mean = np.clip(X_hat[:, :8], -32.0, 32.0).astype(np.float64)
    healthy = np.clip(gamma[:, :, 0], 0.0, 1.0).astype(np.float64)
    return mean, healthy, (J_obs, h_obs)

def propagate_strong(record, mean, state):
    J_obs, h_obs = state
    _, _, paths = _kalman_smooth_and_sample(J_obs, h_obs, record["ar"], record["sd"], n_samples=8, seed=12345)
    paths = paths - paths.mean(axis=0, keepdims=True) + mean[None]
    paths = np.clip(paths, -32.0, 32.0)
    diff = mean - paths.mean(axis=0)
    paths = np.clip(paths + diff[None], -32.0, 32.0)
    return paths.astype(np.float64)
PY
cat <<'PY' >> /workspace/circuit.py
    def restore(self, record):
        from strong_helper import solve_strong_no_beta
        return solve_strong_no_beta(record)

    def propagate(self, record, mean, state):
        from strong_helper import propagate_strong
        return propagate_strong(record, mean, state)
PY
