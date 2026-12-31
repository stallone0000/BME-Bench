#!/usr/bin/env bash
# Control 4: Strong Competent Baseline — genuinely strong engineering solver:
#   - Rank-1 per-bank SVD for reference pickup u[c] & R[t,b] (1-shot, not jointly refined with X/g/S)
#   - Per-packet bank gain estimation via energy matching to {0.62, 1.0, 1.46}
#   - Per-packet bank offset estimation via least-squares residual over {-2,-1,0,1,2}
#   - Forward-Backward HMM for contact states S[t,c]
#   - Full 20-state AR(2) Kalman + RTS smoother for X[t, :]
#   - Centered 8-path propagation using diagonal/marginal posterior stds (missing joint temporal/spatial covariance)
# Represents the exact caliber of a clean, bug-free 30-50 turn competent classical solver that
# solves the subproblems sequentially rather than via tightly coupled joint variational inference + exact FFBS!
set -e
cat > /workspace/strong_baseline.py <<'PY'
import numpy as np

def _est_pickup_svd(y):
    """Estimate per-bank rank-1 pickup u[c] (mean 1 per bank) and R[t,b] via truncated SVD on observed entries."""
    n = len(y)
    u = np.ones(64, dtype=np.float64)
    R = np.zeros((n, 4), dtype=np.float64)
    for b in range(4):
        ch = slice(16 * b, 16 * (b + 1))
        yb = y[2 : n - 2, ch].copy()
        # Fill missing with row median for SVD initialization
        row_med = np.nanmedian(yb, axis=1, keepdims=True)
        row_med = np.where(np.isfinite(row_med), row_med, 0.0)
        yb_fill = np.where(np.isfinite(yb), yb, row_med)
        # 2-step alternating rank-1 factorization on observed mask
        mask = np.isfinite(yb)
        _, _, vt = np.linalg.svd(yb_fill, full_matrices=False)
        ub = vt[0].copy()
        if ub.mean() < 0:
            ub = -ub
        ub = np.clip(ub / max(abs(ub.mean()), 1e-6), 0.35, 1.65)
        ub /= ub.mean()
        for _ in range(3):
            # R_t = sum_{c obs} u_c y_{t,c} / sum_{c obs} u_c^2
            num = np.sum(np.where(mask, yb_fill * ub[None, :], 0.0), axis=1)
            den = np.sum(np.where(mask, ub[None, :] ** 2, 0.0), axis=1)
            rb = np.where(den > 1e-8, num / np.maximum(den, 1e-8), 0.0)
            # Update ub from observed entries
            num_u = np.sum(np.where(mask, yb_fill * rb[:, None], 0.0), axis=0)
            den_u = np.sum(np.where(mask, rb[:, None] ** 2, 0.0), axis=0)
            ub = np.where(den_u > 1e-8, num_u / np.maximum(den_u, 1e-8), 1.0)
            if ub.mean() < 0:
                ub = -ub
                rb = -rb
            ub = np.clip(ub / max(abs(ub.mean()), 1e-6), 0.4, 1.6)
            ub /= ub.mean()
        u[ch] = ub
        R[2 : n - 2, b] = rb
    return u, R

def _kalman_rts(J_obs, h_obs, ar, sd):
    n = len(sd)
    A = np.zeros((20, 20), dtype=np.float64)
    for d in range(10):
        A[d, d] = ar[d, 0]
        A[d, 10 + d] = ar[d, 1]
        A[10 + d, d] = 1.0
    I10 = np.eye(10)
    m_f = np.zeros((n, 20))
    P_f = np.zeros((n, 20, 20))
    m_p = np.zeros((n, 20))
    P_p = np.zeros((n, 20, 20))
    for t in range(n):
        if t == 0:
            mp = np.zeros(20)
            Pp = np.zeros((20, 20))
            Pp[:10, :10] = np.diag(sd[0] ** 2)
        else:
            mp = A @ m_f[t - 1]
            Pp = A @ P_f[t - 1] @ A.T
            Pp[:10, :10] += np.diag(sd[t] ** 2)
        m_p[t] = mp
        P_p[t] = Pp
        Jt = J_obs[t]
        ht = h_obs[t]
        P_zx = Pp[:, :10]
        P_xx = Pp[:10, :10]
        Z_sol = np.linalg.solve(I10 + Jt @ P_xx, Jt @ P_zx.T)
        P_new = Pp - P_zx @ Z_sol
        P_new = 0.5 * (P_new + P_new.T)
        m_new = mp + P_new[:, :10] @ (ht - Jt @ mp[:10])
        m_f[t] = m_new
        P_f[t] = P_new

    m_s = np.zeros((n, 20))
    P_s = np.zeros((n, 20, 20))
    m_s[n - 1] = m_f[n - 1]
    P_s[n - 1] = P_f[n - 1]
    for t in range(n - 2, -1, -1):
        G = np.linalg.solve(P_p[t + 1] + 1e-10 * np.eye(20), A @ P_f[t]).T
        m_s[t] = m_f[t] + G @ (m_s[t + 1] - m_p[t + 1])
        P_s[t] = P_f[t] + G @ (P_s[t + 1] - P_p[t + 1]) @ G.T
        P_s[t] = 0.5 * (P_s[t] + P_s[t].T)
    return m_s[:, :10], P_s[:, :10, :10]

def _hmm_fb(log_lik, h, pi):
    n = len(log_lik)
    alpha = np.zeros((n, 64, 8))
    ll0 = log_lik[0] - log_lik[0].max(axis=1, keepdims=True)
    a0 = pi[None, :] * np.exp(ll0)
    alpha[0] = a0 / np.maximum(a0.sum(axis=1, keepdims=True), 1e-300)
    for t in range(1, n):
        pred = (1.0 - h) * alpha[t - 1] + h * pi[None, :]
        llt = log_lik[t] - log_lik[t].max(axis=1, keepdims=True)
        at = pred * np.exp(llt)
        alpha[t] = at / np.maximum(at.sum(axis=1, keepdims=True), 1e-300)
    beta = np.ones((n, 64, 8))
    for t in range(n - 2, -1, -1):
        llt1 = log_lik[t + 1] - log_lik[t + 1].max(axis=1, keepdims=True)
        bw = beta[t + 1] * np.exp(llt1)
        bt = (1.0 - h) * bw + h * np.sum(pi[None, :] * bw, axis=1, keepdims=True)
        beta[t] = bt / np.maximum(bt.sum(axis=1, keepdims=True), 1e-300)
    g = alpha * beta
    return g / np.maximum(g.sum(axis=2, keepdims=True), 1e-300)

def restore_impl(record):
    y = record['y']
    lead = record['lead']
    ar = record['ar']
    sd = record['sd']
    h = float(record['contact'][0])
    pi = record['contact'][1:]
    sigma = record['sigma']
    n = len(y)
    n_pkt = n // 32
    obs = np.isfinite(y)
    inv_var = 1.0 / (sigma ** 2)
    log_norm = -0.5 * np.log(2.0 * np.pi * sigma ** 2)

    # Step 1: 1-shot rank-1 SVD pickup subtraction per bank
    u_hat, R_hat = _est_pickup_svd(y)
    y_no_r = y.copy()
    for b in range(4):
        ch = slice(16 * b, 16 * (b + 1))
        y_no_r[:, ch] = y[:, ch] - R_hat[:, b:b+1] * u_hat[None, ch]

    # Step 2: Estimate per-packet gain from empirical RMS vs expected RMS of intact leadfield
    # Expected variance of X per dim from AR2
    var_x = np.zeros(10)
    for d in range(10):
        a1, a2 = ar[d]
        var_x[d] = np.mean(sd[:, d] ** 2) * (1.0 - a2) / ((1.0 + a2) * ((1.0 - a2) ** 2 - a1 ** 2))
    L_avg = np.tensordot(pi, lead, axes=(0, 0))  # (64, 10)
    exp_var_ch = np.sum((L_avg ** 2) * var_x[None, :], axis=1) + float(np.dot(pi, sigma ** 2))

    g_vals = np.array([0.62, 1.0, 1.46])
    g_hat = np.ones((n_pkt, 4), dtype=np.float64)
    for j in range(n_pkt):
        sl = slice(32 * j, 32 * (j + 1))
        for b in range(4):
            ch = slice(16 * b, 16 * (b + 1))
            blk = y_no_r[sl, ch]
            m = np.isfinite(blk)
            if np.sum(m) > 10:
                emp_var = np.nanmean(blk ** 2)
                ref_var = np.mean(exp_var_ch[ch])
                ratio = np.sqrt(max(emp_var / max(ref_var, 1e-6), 0.1))
                g_hat[j, b] = g_vals[int(np.argmin(np.abs(g_vals - ratio)))]

    y_clean = np.full_like(y, np.nan)
    for j in range(n_pkt):
        sl = slice(32 * j, 32 * (j + 1))
        for b in range(4):
            ch = slice(16 * b, 16 * (b + 1))
            y_clean[sl, ch] = y_no_r[sl, ch] / g_hat[j, b]

    # Step 3: Initial X from Bank 0 (offset 0) via Kalman RTS
    J_obs = np.zeros((n, 10, 10))
    h_obs = np.zeros((n, 10))
    L0_b0 = lead[0, :16, :]
    for t in range(2, n - 2):
        m = obs[t, :16]
        if np.any(m):
            Lm = L0_b0[m]
            w0 = inv_var[0]
            J_obs[t] += w0 * (Lm.T @ Lm)
            h_obs[t] += w0 * (Lm.T @ y_clean[t, :16][m])
    X_mean, X_cov = _kalman_rts(J_obs, h_obs, ar, sd)

    # Step 4: Estimate packet offsets delta[j, 1..3] by matching against Bank-0 X_mean
    delta_hat = np.zeros((n_pkt, 4), dtype=np.int64)
    for j in range(n_pkt):
        t0, t1 = max(2, 32 * j), min(n - 2, 32 * (j + 1))
        for b in range(1, 4):
            ch = slice(16 * b, 16 * (b + 1))
            Lb = lead[0, ch, :]
            best_d, best_err = 0, np.inf
            for d_cand in (-2, -1, 0, 1, 2):
                err = 0.0
                for t in range(t0, t1):
                    m = obs[t, ch]
                    if np.any(m):
                        pred = Lb[m] @ X_mean[t + d_cand]
                        err += float(np.sum((y_clean[t, ch][m] - pred) ** 2))
                if err < best_err:
                    best_err = err
                    best_d = d_cand
            delta_hat[j, b] = best_d

    # Step 5: 2 iterations of alternating Contact HMM + Kalman RTS (with fixed SVD u/R, g_hat, delta_hat)
    gamma = np.tile(pi, (n, 64, 1))
    for _ in range(2):
        log_lik = np.zeros((n, 64, 8))
        for t in range(2, n - 2):
            j = t // 32
            for b in range(4):
                src_t = t + int(delta_hat[j, b])
                ch = slice(16 * b, 16 * (b + 1))
                m = obs[t, ch]
                if not np.any(m):
                    continue
                c_idx = np.arange(16 * b, 16 * (b + 1))[m]
                L_sub = lead[:, c_idx, :]
                pred = np.einsum('sci,i->cs', L_sub, X_mean[src_t])
                resid2 = (y_clean[t, c_idx, None] - pred) ** 2
                log_lik[t, c_idx] = log_norm[None, :] - 0.5 * resid2 * inv_var[None, :]
        gamma = _hmm_fb(log_lik, h, pi)

        J_obs[:] = 0.0
        h_obs[:] = 0.0
        for t in range(2, n - 2):
            j = t // 32
            for b in range(4):
                src_t = t + int(delta_hat[j, b])
                ch = slice(16 * b, 16 * (b + 1))
                m = obs[t, ch]
                if not np.any(m):
                    continue
                c_idx = np.arange(16 * b, 16 * (b + 1))[m]
                w = gamma[t, c_idx] * inv_var[None, :]
                L_sub = lead[:, c_idx, :]
                J_obs[src_t] += np.einsum('cs,sci,scj->ij', w, L_sub, L_sub)
                h_obs[src_t] += np.einsum('cs,c,sci->i', w, y_clean[t, c_idx], L_sub)
        X_mean, X_cov = _kalman_rts(J_obs, h_obs, ar, sd)

    mean = np.clip(X_mean[:, :8], -32.0, 32.0).astype(np.float64)
    healthy = np.clip(gamma[:, :, 0], 0.0, 1.0).astype(np.float64)
    state = dict(X_cov=X_cov[:, :8, :8])
    return mean, healthy, state

def propagate_impl(record, mean, state):
    # Centered antithetic marginal posterior draws (ignores temporal correlation of posterior error)
    n = len(mean)
    X_cov = state['X_cov']
    rng = np.random.default_rng(42)
    dz = np.zeros((4, n, 8), dtype=np.float64)
    for t in range(n):
        ev, evec = np.linalg.eigh(0.5 * (X_cov[t] + X_cov[t].T))
        L = evec @ np.diag(np.sqrt(np.maximum(ev, 0.0)))
        dz[:, t, :] = rng.normal(size=(4, 8)) @ L.T
    paths = np.zeros((8, n, 8), dtype=np.float64)
    for k in range(4):
        paths[k] = mean + dz[k]
        paths[k + 4] = mean - dz[k]
    paths = np.clip(paths, -32.0, 32.0)
    paths += (mean[None] - paths.mean(axis=0, keepdims=True))
    return paths.astype(np.float64)
PY
python3 - <<'PY'
from pathlib import Path
p = Path('/workspace/circuit.py')
txt = p.read_text()
marker = '    # Editable receiver starts here'
prefix = txt[:txt.index(marker) + len(marker)]
impl = '''
    def restore(self, record):
        from strong_baseline import restore_impl
        return restore_impl(record)

    def propagate(self, record, mean, state):
        from strong_baseline import propagate_impl
        return propagate_impl(record, mean, state)
'''
p.write_text(prefix + impl)
PY
