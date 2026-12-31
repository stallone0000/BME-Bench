"""Build and execute all Role B independent controls (1 blind reference + 5 wrong controls)
against the frozen hidden verifier /tests/test.sh inside the task Docker image.
"""

import json
import os
import shutil
import subprocess
import sys
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-281-medicalimage-spinflowsim-a-blood-f"
ENV_SYN = os.path.join(TASK_DIR, "environment", "syn.py")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
CTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-281-medicalimage-spinflowsim-a-blood-f/b-controls"
IMAGE = "bmebench-b-bme-281-medicalimage-spinflowsim-a-blood-f:verify"
MARKER = "    # BEGIN EXTENSION"

ENCODE_IMPL = '''
    @staticmethod
    def encode(walk, gradients, dt):
        gamma = 267.522187e6
        phase = -gamma * float(dt) * np.einsum("acl,cls->as", gradients, walk, optimize=True)
        sig = np.mean(np.exp(1j * phase), axis=1)
        return np.abs(sig).astype(np.float64)
'''

REF_EXT = ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        return _b_ref_reconstruct(y, b, x, sigma, spectra, properties)


def _b_schur_step_1d(r, w_wt, x, sigma, thresh_mult=26.0):
    V = len(r)
    W0 = float(np.sum(w_wt))
    if W0 < 1e-8:
        return 0, 0, 0.0
    wx = w_wt * x
    W1 = float(np.sum(wx))
    W2 = float(np.sum(wx * x))
    wr = w_wt * r
    R0 = float(np.sum(wr))
    R1 = float(np.sum(wr * x))
    det = max(W0 * W2 - W1 * W1, 1e-12)
    i00, i01, i11 = W2 / det, -W1 / det, W0 / det
    u0 = i00 * R0 + i01 * R1
    u1 = i01 * R0 + i11 * R1
    res = r - u0 - u1 * x
    P_w = np.concatenate([[0.0], np.cumsum(w_wt)])
    P_wx = np.concatenate([[0.0], np.cumsum(wx)])
    P_wres = np.concatenate([[0.0], np.cumsum(w_wt * res)])
    idx = np.arange(0, V + 1, 4)
    if idx[-1] != V:
        idx = np.append(idx, V)
    I0 = P_w[idx][None, :] - P_w[idx][:, None]
    I1 = P_wx[idx][None, :] - P_wx[idx][:, None]
    Ir = P_wres[idx][None, :] - P_wres[idx][:, None]
    den = I0 - (i00 * I0 * I0 + 2.0 * i01 * I0 * I1 + i11 * I1 * I1)
    span = idx[None, :] - idx[:, None]
    valid = (span >= 12) & (span <= V - 12) & (den > 1e-6 * W0)
    score = np.where(valid, (Ir * Ir) / np.maximum(den, 1e-12), 0.0)
    fb = int(np.argmax(score))
    bi, bj = divmod(fb, len(idx))
    thresh = thresh_mult * (sigma * sigma)
    if score[bi, bj] < thresh:
        return 0, 0, 0.0
    ls = np.arange(max(0, idx[bi] - 4), min(V - 12, idx[bi] + 4) + 1)
    es = np.arange(max(12, idx[bj] - 4), min(V, idx[bj] + 4) + 1)
    I0r = P_w[es][None, :] - P_w[ls][:, None]
    I1r = P_wx[es][None, :] - P_wx[ls][:, None]
    Irr = P_wres[es][None, :] - P_wres[ls][:, None]
    den_r = I0r - (i00 * I0r * I0r + 2.0 * i01 * I0r * I1r + i11 * I1r * I1r)
    span_r = es[None, :] - ls[:, None]
    val_r = (span_r >= 12) & (span_r <= V - 12) & (den_r > 1e-6 * W0)
    sc_r = np.where(val_r, (Irr * Irr) / np.maximum(den_r, 1e-12), 0.0)
    fbr = int(np.argmax(sc_r))
    ri, rj = divmod(fbr, len(es))
    if sc_r[ri, rj] < thresh:
        return 0, 0, 0.0
    return int(ls[ri]), int(es[rj]), float(Irr[ri, rj] / den_r[ri, rj])


def _b_local_spike_mask(r, s_col, obs_col, sigma):
    V = len(r)
    good = obs_col.copy()
    idx_obs = np.flatnonzero(good)
    if idx_obs.size < 10:
        return good
    r_fill = np.interp(np.arange(V), idx_obs, r[idx_obs])
    pad = np.pad(r_fill, 3, mode="edge")
    med7 = np.median(np.stack([pad[k:k + V] for k in range(7)], axis=0), axis=0)
    resid = np.abs(r - med7) * s_col
    good &= resid < max(4.2 * sigma, 0.020)
    return good


def _b_fit_gain_joint(y, s, x, sigma, use_model_resid=False, prev_gain=None):
    V, T, M = y.shape
    obs = np.isfinite(y)
    s_safe = np.maximum(s, 1e-6)
    s2 = s * s
    r_all = np.where(obs, y / s_safe - 1.0, 0.0)
    W = np.zeros((V, T, M), dtype=float)
    if use_model_resid and prev_gain is not None:
        res = np.where(obs, y - prev_gain * s, 0.0)
        u = np.abs(res) / (3.0 * max(sigma, 1e-4))
        rob = np.where(u < 1.2, 1.0, np.where(u < 2.8, (1.0 - ((u - 1.2) / 1.6) ** 2) ** 2, 0.0))
        W = np.where(obs, rob * s2, 0.0)
    else:
        for t in range(T):
            for m in range(M):
                ok = _b_local_spike_mask(r_all[:, t, m], s[:, t, m], obs[:, t, m], sigma)
                W[:, t, m] = np.where(ok, s2[:, t, m], 0.0)

    def solve_m(m, ivs, Wm):
        active_t = [t for t in range(T) if ivs[t][1] > ivs[t][0]]
        n_p = 2 * (T - 1) + len(active_t)
        H = np.zeros((n_p, n_p), dtype=float)
        g = np.zeros(n_p, dtype=float)
        tm1 = T - 1
        for t in range(T):
            wt = Wm[:, t]; rt = r_all[:, t, m]
            w0 = float(wt.sum()); w1 = float((wt * x).sum()); w2 = float((wt * x * x).sum())
            r0 = float((wt * rt).sum()); r1 = float((wt * rt * x).sum())
            if t < tm1:
                idx0, sgn0 = [t], [1.0]; idx1, sgn1 = [tm1 + t], [1.0]
            else:
                idx0, sgn0 = list(range(tm1)), [-1.0] * tm1
                idx1, sgn1 = list(range(tm1, 2 * tm1)), [-1.0] * tm1
            for ia, sa in zip(idx0, sgn0):
                g[ia] += sa * r0
                for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w0
                for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w1
            for ia, sa in zip(idx1, sgn1):
                g[ia] += sa * r1
                for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w1
                for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w2
            l_b, e_b = ivs[t]
            if e_b > l_b:
                ic = 2 * tm1 + active_t.index(t)
                ws = wt[l_b:e_b]; xs = x[l_b:e_b]; rs = rt[l_b:e_b]
                s0 = float(ws.sum()); s1 = float((ws * xs).sum()); sr = float((ws * rs).sum())
                H[ic, ic] += s0; g[ic] += sr
                for ia, sa in zip(idx0, sgn0): H[ia, ic] += sa * s0; H[ic, ia] += sa * s0
                for ia, sa in zip(idx1, sgn1): H[ia, ic] += sa * s1; H[ic, ia] += sa * s1
        H[np.diag_indices(n_p)] += 1e-10
        sol = np.linalg.solve(H, g)
        a0m = np.empty(T); a0m[:tm1] = sol[:tm1]; a0m[tm1] = -sol[:tm1].sum()
        a1m = np.empty(T); a1m[:tm1] = sol[tm1:2 * tm1]; a1m[tm1] = -sol[tm1:2 * tm1].sum()
        gm = 1.0 + a0m[None, :] + a1m[None, :] * x[:, None]
        for j, t in enumerate(active_t):
            l_b, e_b = ivs[t]
            gm[l_b:e_b, t] += sol[2 * tm1 + j]
        return gm

    gain = np.ones((V, T, M))
    for it in range(2):
        if it == 1:
            res = np.where(obs, y - gain * s, 0.0)
            u = np.abs(res) / (2.5 * max(sigma, 1e-4))
            rob = np.where(u < 1.3, 1.0, np.where(u < 2.8, (1.0 - ((u - 1.3) / 1.5) ** 2) ** 2, 0.0))
            W = np.where(obs, rob * s2, 0.0)
        for m in range(M):
            ivs = []
            for t in range(T):
                l_b, e_b, _ = _b_schur_step_1d(r_all[:, t, m], W[:, t, m], x, sigma, thresh_mult=26.0)
                ivs.append((l_b, e_b))
            gain[:, :, m] = solve_m(m, ivs, W[:, :, m])
    return np.clip(gain, 0.45, 1.55)


def _b_ref_reconstruct(y, b, x, sigma, spectra, properties):
    V, T, M = y.shape
    N, K, _A = spectra.shape
    is_b0 = b == 0.0
    is_vasc = (b > 0.0) & (b <= 100.0)
    is_hi = b > 100.0
    n_vasc = int(is_vasc.sum())
    b_hi = b[is_hi]
    b_vasc = b[is_vasc]
    S_obs = spectra[:, :, :n_vasc]
    obs = np.isfinite(y)
    gain = np.ones((V, T, M), dtype=float)
    if is_b0.any():
        gain[:, :, is_b0] = _b_fit_gain_joint(y[:, :, is_b0], np.ones((V, T, int(is_b0.sum()))), x, sigma)

    y_hi = y[:, :, is_hi]
    med_hi_t = np.nanmedian(y_hi, axis=1, keepdims=True)
    y_hi_clean = np.where(np.abs(y_hi - med_hi_t) < 0.35, y_hi, np.nan)
    with np.errstate(all="ignore"):
        mean_hi = np.nanmean(y_hi_clean, axis=1)
    mean_hi = np.where(np.isfinite(mean_hi), mean_hi, np.squeeze(med_hi_t, axis=1))
    d_grid = np.linspace(0.2, 3.0, 141)
    E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
    fin_hi = np.isfinite(mean_hi)
    m_hi_z = np.where(fin_hi, mean_hi, 0.0)
    num = np.einsum("vm,gm->vg", m_hi_z, E_grid)
    den = np.einsum("vm,gm->vg", fin_hi.astype(float), E_grid * E_grid)
    one_m_f = np.clip(num / np.maximum(den, 1e-12), 0.5, 1.0)
    pred_hi = one_m_f[:, :, None] * E_grid[None, :, :]
    err_hi = np.sum(np.where(fin_hi[:, None, :], (m_hi_z[:, None, :] - pred_hi) ** 2, 0.0), axis=2)
    best_g = np.argmin(err_hi, axis=1)
    d = d_grid[best_g].copy()
    f = np.clip(1.0 - one_m_f[np.arange(V), best_g], 0.01, 0.5)

    E_hi_init = (1.0 - f[:, None]) * np.exp(-d[:, None] * b_hi[None, :] / 1000.0)
    gain[:, :, is_hi] = _b_fit_gain_joint(
        y[:, :, is_hi], np.broadcast_to(E_hi_init[:, None, :], (V, T, int(is_hi.sum()))).copy(), x, sigma
    )
    y_vasc = y[:, :, is_vasc]
    with np.errstate(all="ignore"):
        med_v_t = np.nanmedian(y_vasc, axis=1, keepdims=True)
        y_v_clean = np.where(np.abs(y_vasc - med_v_t) < 0.35, y_vasc, np.nan)
        mean_v = np.nanmean(y_v_clean, axis=1)
    mean_v = np.where(np.isfinite(mean_v), np.maximum(mean_v, 0.1), 0.5)
    gain[:, :, is_vasc] = _b_fit_gain_joint(
        y_vasc, np.broadcast_to(mean_v[:, None, :], (V, T, n_vasc)).copy(), x, sigma * 2.5
    )

    S0 = S_obs[:, :-1, :]
    dS = S_obs[:, 1:, :] - S0
    th = 2.0 * np.pi * np.arange(T) / T
    H_hi = np.column_stack([np.cos(3 * th), np.sin(3 * th), np.cos(4 * th)])
    Q_hi, _ = np.linalg.qr(H_hi)
    P_hi = Q_hi @ Q_hi.T

    w = np.zeros((V, T, N, K), dtype=float)
    s_est = np.ones((V, T, M), dtype=float)
    n_alt = 5
    for alt in range(n_alt):
        if alt == 0:
            rob_w = obs.astype(float)
        else:
            res_all = np.where(obs, y - gain * s_est, 0.0)
            sc = max(sigma, 1e-4) * (3.2 if alt == 1 else 2.5)
            u_r = np.abs(res_all) / sc
            rob_w = np.where(obs, np.where(u_r < 1.5, 1.0, np.where(u_r < 3.2, (1.0 - ((u_r - 1.5) / 1.7) ** 2) ** 2, 0.0)), 0.0)
        W_eff = rob_w * (gain * gain)
        y_over_g = np.where(obs, y / np.maximum(gain, 0.45), 0.0)
        E_vasc = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
        z_vasc = y_over_g[:, :, is_vasc] - (1.0 - f[:, None, None]) * E_vasc[:, None, :]
        W_v = W_eff[:, :, is_vasc]

        cost_vn = np.zeros((V, N), dtype=float)
        u_vtn = np.zeros((V, T, N), dtype=float)
        for v0 in range(0, V, 64):
            v1 = min(V, v0 + 64)
            zv = z_vasc[v0:v1]; Wv = W_v[v0:v1]; Wz = Wv * zv
            Wz2 = np.sum(Wv * zv * zv, axis=2)
            Wz_S0 = np.einsum("ctm,nkm->ctnk", Wz, S0)
            Wz_dS = np.einsum("ctm,nkm->ctnk", Wz, dS)
            W_S0S0 = np.einsum("ctm,nkm->ctnk", Wv, S0 * S0)
            W_S0dS = np.einsum("ctm,nkm->ctnk", Wv, S0 * dS)
            W_dSdS = np.einsum("ctm,nkm->ctnk", Wv, dS * dS)
            fc = f[v0:v1, None, None, None]; fc2 = fc * fc
            al = np.clip((fc * Wz_dS - fc2 * W_S0dS) / np.maximum(fc2 * W_dSdS, 1e-15), 0.0, 1.0)
            loss_k = Wz2[:, :, None, None] - 2.0 * fc * (Wz_S0 + al * Wz_dS) + fc2 * (W_S0S0 + 2.0 * al * W_S0dS + al * al * W_dSdS)
            bk = np.argmin(loss_k, axis=3)
            ci = np.arange(v1 - v0)[:, None, None]; ti = np.arange(T)[None, :, None]; ni = np.arange(N)[None, None, :]
            cost_vn[v0:v1] = np.sum(loss_k[ci, ti, ni, bk], axis=1)
            u_vtn[v0:v1] = bk + al[ci, ti, ni, bk]

        logp = -(cost_vn - cost_vn.min(axis=1, keepdims=True)) / (2.0 * sigma * sigma)
        p_vn = np.exp(np.clip(logp, -60.0, 0.0))
        p_vn /= np.sum(p_vn, axis=1, keepdims=True)

        if alt == n_alt - 1:
            for v in range(V):
                top_ns = np.flatnonzero(p_vn[v] > 1e-4)
                for n in top_ns:
                    u_vec = u_vtn[v, :, n].copy()
                    k0v = np.minimum(np.floor(u_vec).astype(int), K - 2)
                    dS_cur = dS[n, k0v]
                    info_t = (f[v] ** 2) * np.sum(W_v[v] * dS_cur * dS_cur, axis=1) / (sigma * sigma)
                    sat = (u_vec <= 0.02) | (u_vec >= K - 1.02)
                    if not np.all(sat):
                        lam_hf = 1.0 / 0.10
                        A_mat = np.diag(np.where(sat, info_t * 5.0 + 1e3, info_t)) + lam_hf * P_hi
                        rhs = np.where(sat, (info_t * 5.0 + 1e3) * u_vec, info_t * u_vec)
                        u_vtn[v, :, n] = np.clip(np.linalg.solve(A_mat, rhs), 0.0, K - 1.0)

        w.fill(0.0)
        for v in range(V):
            top_ns = np.flatnonzero(p_vn[v] > 1e-7)
            p_sub = p_vn[v, top_ns]; p_sub /= p_sub.sum()
            for idx_n, n in enumerate(top_ns):
                pn = p_sub[idx_n]
                u_vec = u_vtn[v, :, n]
                k0v = np.minimum(np.floor(u_vec).astype(int), K - 2)
                al = u_vec - k0v
                for t in range(T):
                    w[v, t, n, k0v[t]] += pn * (1.0 - al[t])
                    w[v, t, n, k0v[t] + 1] += pn * al[t]

        B_est = np.zeros((V, T, M), dtype=float)
        B_est[:, :, is_b0] = 1.0
        B_est[:, :, is_vasc] = np.einsum("vtnk,nkm->vtm", w, S_obs)
        for _ in range(5):
            E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
            s_cur = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
            res = y_over_g - s_cur
            J_f = B_est - E_all[:, None, :]
            J_d = -(1.0 - f[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :]
            Hff = np.sum(W_eff * J_f * J_f, axis=(1, 2)) + 1e-10
            Hfd = np.sum(W_eff * J_f * J_d, axis=(1, 2))
            Hdd = np.sum(W_eff * J_d * J_d, axis=(1, 2)) + 1e-10
            gf = np.sum(W_eff * J_f * res, axis=(1, 2))
            gd = np.sum(W_eff * J_d * res, axis=(1, 2))
            det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-16)
            f = np.clip(f + np.clip((Hdd * gf - Hfd * gd) / det, -0.1, 0.1), 0.0, 0.5)
            d = np.clip(d + np.clip((-Hfd * gf + Hff * gd) / det, -0.4, 0.4), 0.2, 3.0)
        E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
        s_est = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
        if alt < n_alt - 1:
            gain = _b_fit_gain_joint(y, s_est, x, sigma, use_model_resid=(alt >= 1), prev_gain=gain)
    return f, d, w, gain
'''

CTRL3_DECOUPLED_STATIC_EXT = ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _A = spectra.shape
        is_hi = b > 100.0
        is_vasc = (b > 0.0) & (b <= 100.0)
        b_hi = b[is_hi]
        b_vasc = b[is_vasc]
        S_obs = spectra[:, :, :int(is_vasc.sum())]
        gain = np.ones((V, T, M), dtype=np.float64)
        med_hi = np.nanmedian(y[:, :, is_hi], axis=1)
        d_grid = np.linspace(0.2, 3.0, 141)
        E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
        fin = np.isfinite(med_hi); mz = np.where(fin, med_hi, 0.0)
        omf = np.clip(np.einsum("vm,gm->vg", mz, E_grid) / np.maximum(np.einsum("vm,gm->vg", fin.astype(float), E_grid * E_grid), 1e-12), 0.5, 1.0)
        bg = np.argmin(np.sum(np.where(fin[:, None, :], (mz[:, None, :] - omf[:, :, None] * E_grid[None, :, :]) ** 2, 0.0), axis=2), axis=1)
        d = d_grid[bg]
        f = np.clip(1.0 - omf[np.arange(V), bg], 0.0, 0.5)
        # Static average vascular spectrum across phases
        med_v = np.nanmedian(y[:, :, is_vasc], axis=1)
        E_v = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
        B_hat = (med_v - (1.0 - f[:, None]) * E_v) / np.maximum(f[:, None], 0.02)
        fin_v = np.isfinite(B_hat)
        B_z = np.where(fin_v, B_hat, 0.0)
        diff = np.where(fin_v[:, None, None, :], B_z[:, None, None, :] - S_obs[None, :, :, :], 0.0)
        sse = np.sum(diff * diff, axis=3)  # (V, N, K)
        flat = np.argmin(sse.reshape(V, N * K), axis=1)
        n_b, k_b = np.divmod(flat, K)
        w = np.zeros((V, T, N, K), dtype=np.float64)
        w[np.arange(V)[:, None], np.arange(T)[None, :], n_b[:, None], k_b[:, None]] = 1.0
        return f, d, w, gain
'''

CTRL4A_SCB_AFFINE_EXT = ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _A = spectra.shape
        is_b0 = b == 0.0; is_vasc = (b > 0.0) & (b <= 100.0); is_hi = b > 100.0
        b_hi = b[is_hi]; b_vasc = b[is_vasc]; S_obs = spectra[:, :, :int(is_vasc.sum())]
        obs = np.isfinite(y)

        def fit_aff(y_in, s_in, prev_g=None):
            s_safe = np.maximum(s_in, 1e-6)
            r_all = np.where(obs, y_in / s_safe - 1.0, 0.0)
            if prev_g is None:
                W = np.where(obs, s_in * s_in, 0.0)
            else:
                res = np.where(obs, y_in - prev_g * s_in, 0.0)
                u = np.abs(res) / (2.8 * max(sigma, 1e-4))
                rob = np.where(u < 1.3, 1.0, np.where(u < 3.0, (1.0 - ((u - 1.3) / 1.7) ** 2) ** 2, 0.0))
                W = np.where(obs, rob * s_in * s_in, 0.0)
            W00 = W.sum(axis=0); W01 = (W * x[:, None, None]).sum(axis=0); W11 = (W * (x * x)[:, None, None]).sum(axis=0)
            R0 = (W * r_all).sum(axis=0); R1 = (W * r_all * x[:, None, None]).sum(axis=0)
            det = np.maximum(W00 * W11 - W01 * W01, 1e-12)
            a0 = (W11 * R0 - W01 * R1) / det
            a1 = (-W01 * R0 + W00 * R1) / det
            a0 -= a0.mean(axis=0, keepdims=True)
            a1 -= a1.mean(axis=0, keepdims=True)
            return np.clip(1.0 + a0[None, :, :] + a1[None, :, :] * x[:, None, None], 0.45, 1.55)

        gain = np.ones((V, T, M))
        y_hi = y[:, :, is_hi]
        med_hi = np.nanmedian(y_hi, axis=1)
        d_grid = np.linspace(0.2, 3.0, 141)
        E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
        fin_hi = np.isfinite(med_hi); m_hi_z = np.where(fin_hi, med_hi, 0.0)
        one_m_f = np.clip(np.einsum("vm,gm->vg", m_hi_z, E_grid) / np.maximum(np.einsum("vm,gm->vg", fin_hi.astype(float), E_grid * E_grid), 1e-12), 0.5, 1.0)
        best_g = np.argmin(np.sum(np.where(fin_hi[:, None, :], (m_hi_z[:, None, :] - one_m_f[:, :, None] * E_grid[None, :, :]) ** 2, 0.0), axis=2), axis=1)
        d = d_grid[best_g].copy()
        f = np.clip(1.0 - one_m_f[np.arange(V), best_g], 0.01, 0.5)
        S0 = S_obs[:, :-1, :]; dS = S_obs[:, 1:, :] - S0
        w = np.zeros((V, T, N, K)); s_est = np.ones((V, T, M))
        for alt in range(4):
            if alt == 0: rob_w = obs.astype(float)
            else:
                res_all = np.where(obs, y - gain * s_est, 0.0)
                u_r = np.abs(res_all) / (2.8 * max(sigma, 1e-4))
                rob_w = np.where(obs, np.where(u_r < 1.5, 1.0, np.where(u_r < 3.2, (1.0 - ((u_r - 1.5) / 1.7) ** 2) ** 2, 0.0)), 0.0)
            W_eff = rob_w * gain * gain
            y_over_g = np.where(obs, y / np.maximum(gain, 0.45), 0.0)
            E_vasc = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
            z_vasc = y_over_g[:, :, is_vasc] - (1.0 - f[:, None, None]) * E_vasc[:, None, :]
            W_v = W_eff[:, :, is_vasc]
            cost_vn = np.zeros((V, N)); u_vtn = np.zeros((V, T, N))
            for v0 in range(0, V, 64):
                v1 = min(V, v0 + 64)
                zv = z_vasc[v0:v1]; Wv = W_v[v0:v1]; Wz = Wv * zv
                Wz2 = np.sum(Wv * zv * zv, axis=2)
                Wz_S0 = np.einsum("ctm,nkm->ctnk", Wz, S0); Wz_dS = np.einsum("ctm,nkm->ctnk", Wz, dS)
                W_S0S0 = np.einsum("ctm,nkm->ctnk", Wv, S0 * S0); W_S0dS = np.einsum("ctm,nkm->ctnk", Wv, S0 * dS); W_dSdS = np.einsum("ctm,nkm->ctnk", Wv, dS * dS)
                fc = f[v0:v1, None, None, None]; fc2 = fc * fc
                al = np.clip((fc * Wz_dS - fc2 * W_S0dS) / np.maximum(fc2 * W_dSdS, 1e-15), 0.0, 1.0)
                loss_k = Wz2[:, :, None, None] - 2.0 * fc * (Wz_S0 + al * Wz_dS) + fc2 * (W_S0S0 + 2.0 * al * W_S0dS + al * al * W_dSdS)
                bk = np.argmin(loss_k, axis=3)
                ci = np.arange(v1 - v0)[:, None, None]; ti = np.arange(T)[None, :, None]; ni = np.arange(N)[None, None, :]
                cost_vn[v0:v1] = np.sum(loss_k[ci, ti, ni, bk], axis=1)
                u_vtn[v0:v1] = bk + al[ci, ti, ni, bk]
            logp = -(cost_vn - cost_vn.min(axis=1, keepdims=True)) / (2.0 * sigma * sigma)
            p_vn = np.exp(np.clip(logp, -60.0, 0.0)); p_vn /= p_vn.sum(axis=1, keepdims=True)
            w.fill(0.0)
            for v in range(V):
                top = np.flatnonzero(p_vn[v] > 1e-6); ps = p_vn[v, top]; ps /= ps.sum()
                for j, n in enumerate(top):
                    uv = u_vtn[v, :, n]; k0 = np.minimum(np.floor(uv).astype(int), K - 2); al = uv - k0
                    for t in range(T):
                        w[v, t, n, k0[t]] += ps[j] * (1.0 - al[t])
                        w[v, t, n, k0[t] + 1] += ps[j] * al[t]
            B_est = np.zeros((V, T, M)); B_est[:, :, is_b0] = 1.0; B_est[:, :, is_vasc] = np.einsum("vtnk,nkm->vtm", w, S_obs)
            for _ in range(4):
                E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
                s_cur = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
                res = y_over_g - s_cur; J_f = B_est - E_all[:, None, :]
                J_d = -(1.0 - f[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :]
                Hff = np.sum(W_eff * J_f * J_f, axis=(1, 2)) + 1e-10; Hfd = np.sum(W_eff * J_f * J_d, axis=(1, 2)); Hdd = np.sum(W_eff * J_d * J_d, axis=(1, 2)) + 1e-10
                gf = np.sum(W_eff * J_f * res, axis=(1, 2)); gd = np.sum(W_eff * J_d * res, axis=(1, 2))
                det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-16)
                f = np.clip(f + np.clip((Hdd * gf - Hfd * gd) / det, -0.1, 0.1), 0.0, 0.5)
                d = np.clip(d + np.clip((-Hfd * gf + Hff * gd) / det, -0.4, 0.4), 0.2, 3.0)
            E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
            s_est = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
            if alt < 3:
                gain = fit_aff(y, s_est, prev_g=(gain if alt >= 1 else None))
        return f, d, w, gain
'''

CTRL4B_SCB_L2_STEP_EXT = ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        return _b_scb_l2_reconstruct(y, b, x, sigma, spectra, properties)
''' + REF_EXT.split("def _b_schur_step_1d")[1].split("def _b_local_spike_mask")[0]

# Build CTRL4B cleanly using _b_schur_step_1d
CTRL4B_SCB_L2_STEP_EXT = ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _A = spectra.shape
        is_b0 = b == 0.0; is_vasc = (b > 0.0) & (b <= 100.0); is_hi = b > 100.0
        b_hi = b[is_hi]; b_vasc = b[is_vasc]; S_obs = spectra[:, :, :int(is_vasc.sum())]
        obs = np.isfinite(y)

        def schur_1d(r, w_wt):
            W0 = float(np.sum(w_wt))
            if W0 < 1e-8: return 0, 0
            wx = w_wt * x; W1 = float(np.sum(wx)); W2 = float(np.sum(wx * x))
            wr = w_wt * r; R0 = float(np.sum(wr)); R1 = float(np.sum(wr * x))
            det = max(W0 * W2 - W1 * W1, 1e-12)
            i00, i01, i11 = W2 / det, -W1 / det, W0 / det
            u0 = i00 * R0 + i01 * R1; u1 = i01 * R0 + i11 * R1
            res = r - u0 - u1 * x
            P_w = np.concatenate([[0.0], np.cumsum(w_wt)])
            P_wx = np.concatenate([[0.0], np.cumsum(wx)])
            P_wres = np.concatenate([[0.0], np.cumsum(w_wt * res)])
            idx = np.arange(0, V + 1, 4)
            if idx[-1] != V: idx = np.append(idx, V)
            I0 = P_w[idx][None, :] - P_w[idx][:, None]
            I1 = P_wx[idx][None, :] - P_wx[idx][:, None]
            Ir = P_wres[idx][None, :] - P_wres[idx][:, None]
            den = I0 - (i00 * I0 * I0 + 2.0 * i01 * I0 * I1 + i11 * I1 * I1)
            span = idx[None, :] - idx[:, None]
            valid = (span >= 12) & (span <= V - 12) & (den > 1e-6 * W0)
            score = np.where(valid, (Ir * Ir) / np.maximum(den, 1e-12), 0.0)
            bi, bj = divmod(int(np.argmax(score)), len(idx))
            if score[bi, bj] < 26.0 * sigma * sigma: return 0, 0
            return int(idx[bi]), int(idx[bj])

        def fit_g_l2(y_in, s_in):
            obs_in = np.isfinite(y_in)
            s_safe = np.maximum(s_in, 1e-6)
            r_all = np.where(obs_in, y_in / s_safe - 1.0, 0.0)
            W = np.where(obs_in, s_in * s_in, 0.0)
            g_out = np.ones_like(y_in)
            tm1 = T - 1
            for m in range(y_in.shape[2]):
                ivs = [schur_1d(r_all[:, t, m], W[:, t, m]) for t in range(T)]
                active_t = [t for t in range(T) if ivs[t][1] > ivs[t][0]]
                n_p = 2 * tm1 + len(active_t)
                H = np.zeros((n_p, n_p)); gv = np.zeros(n_p)
                for t in range(T):
                    wt = W[:, t, m]; rt = r_all[:, t, m]
                    w0 = float(wt.sum()); w1 = float((wt * x).sum()); w2 = float((wt * x * x).sum())
                    r0 = float((wt * rt).sum()); r1 = float((wt * rt * x).sum())
                    if t < tm1: idx0, sgn0, idx1, sgn1 = [t], [1.0], [tm1 + t], [1.0]
                    else: idx0, sgn0, idx1, sgn1 = list(range(tm1)), [-1.0]*tm1, list(range(tm1, 2*tm1)), [-1.0]*tm1
                    for ia, sa in zip(idx0, sgn0):
                        gv[ia] += sa * r0
                        for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w0
                        for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w1
                    for ia, sa in zip(idx1, sgn1):
                        gv[ia] += sa * r1
                        for ib, sb in zip(idx0, sgn0): H[ia, ib] += sa * sb * w1
                        for ib, sb in zip(idx1, sgn1): H[ia, ib] += sa * sb * w2
                    l_b, e_b = ivs[t]
                    if e_b > l_b:
                        ic = 2 * tm1 + active_t.index(t)
                        ws = wt[l_b:e_b]; xs = x[l_b:e_b]; rs = rt[l_b:e_b]
                        s0 = float(ws.sum()); s1 = float((ws * xs).sum()); sr = float((ws * rs).sum())
                        H[ic, ic] += s0; gv[ic] += sr
                        for ia, sa in zip(idx0, sgn0): H[ia, ic] += sa * s0; H[ic, ia] += sa * s0
                        for ia, sa in zip(idx1, sgn1): H[ia, ic] += sa * s1; H[ic, ia] += sa * s1
                H[np.diag_indices(n_p)] += 1e-10
                sol = np.linalg.solve(H, gv)
                a0m = np.empty(T); a0m[:tm1] = sol[:tm1]; a0m[tm1] = -sol[:tm1].sum()
                a1m = np.empty(T); a1m[:tm1] = sol[tm1:2*tm1]; a1m[tm1] = -sol[tm1:2*tm1].sum()
                gm = 1.0 + a0m[None, :] + a1m[None, :] * x[:, None]
                for j, t in enumerate(active_t):
                    l_b, e_b = ivs[t]
                    gm[l_b:e_b, t] += sol[2 * tm1 + j]
                g_out[:, :, m] = gm
            return np.clip(g_out, 0.45, 1.55)

        gain = np.ones((V, T, M))
        gain[:, :, is_b0] = fit_g_l2(y[:, :, is_b0], np.ones((V, T, int(is_b0.sum()))))
        with np.errstate(all="ignore"):
            med_hi = np.nanmean(y[:, :, is_hi], axis=1)
        d_grid = np.linspace(0.2, 3.0, 141)
        E_grid = np.exp(-d_grid[:, None] * b_hi[None, :] / 1000.0)
        fin_hi = np.isfinite(med_hi); m_hi_z = np.where(fin_hi, med_hi, 0.0)
        one_m_f = np.clip(np.einsum("vm,gm->vg", m_hi_z, E_grid) / np.maximum(np.einsum("vm,gm->vg", fin_hi.astype(float), E_grid * E_grid), 1e-12), 0.5, 1.0)
        best_g = np.argmin(np.sum(np.where(fin_hi[:, None, :], (m_hi_z[:, None, :] - one_m_f[:, :, None] * E_grid[None, :, :]) ** 2, 0.0), axis=2), axis=1)
        d = d_grid[best_g].copy(); f = np.clip(1.0 - one_m_f[np.arange(V), best_g], 0.01, 0.5)
        S0 = S_obs[:, :-1, :]; dS = S_obs[:, 1:, :] - S0
        w = np.zeros((V, T, N, K))
        for alt in range(4):
            W_eff = obs.astype(float) * gain * gain
            y_over_g = np.where(obs, y / np.maximum(gain, 0.45), 0.0)
            E_vasc = np.exp(-d[:, None] * b_vasc[None, :] / 1000.0)
            z_vasc = y_over_g[:, :, is_vasc] - (1.0 - f[:, None, None]) * E_vasc[:, None, :]
            W_v = W_eff[:, :, is_vasc]
            cost_vn = np.zeros((V, N)); u_vtn = np.zeros((V, T, N))
            for v0 in range(0, V, 64):
                v1 = min(V, v0 + 64)
                zv = z_vasc[v0:v1]; Wv = W_v[v0:v1]; Wz = Wv * zv
                Wz2 = np.sum(Wv * zv * zv, axis=2)
                Wz_S0 = np.einsum("ctm,nkm->ctnk", Wz, S0); Wz_dS = np.einsum("ctm,nkm->ctnk", Wz, dS)
                W_S0S0 = np.einsum("ctm,nkm->ctnk", Wv, S0 * S0); W_S0dS = np.einsum("ctm,nkm->ctnk", Wv, S0 * dS); W_dSdS = np.einsum("ctm,nkm->ctnk", Wv, dS * dS)
                fc = f[v0:v1, None, None, None]; fc2 = fc * fc
                al = np.clip((fc * Wz_dS - fc2 * W_S0dS) / np.maximum(fc2 * W_dSdS, 1e-15), 0.0, 1.0)
                loss_k = Wz2[:, :, None, None] - 2.0 * fc * (Wz_S0 + al * Wz_dS) + fc2 * (W_S0S0 + 2.0 * al * W_S0dS + al * al * W_dSdS)
                bk = np.argmin(loss_k, axis=3)
                ci = np.arange(v1 - v0)[:, None, None]; ti = np.arange(T)[None, :, None]; ni = np.arange(N)[None, None, :]
                cost_vn[v0:v1] = np.sum(loss_k[ci, ti, ni, bk], axis=1)
                u_vtn[v0:v1] = bk + al[ci, ti, ni, bk]
            logp = -(cost_vn - cost_vn.min(axis=1, keepdims=True)) / (2.0 * sigma * sigma)
            p_vn = np.exp(np.clip(logp, -60.0, 0.0)); p_vn /= p_vn.sum(axis=1, keepdims=True)
            w.fill(0.0)
            for v in range(V):
                top = np.flatnonzero(p_vn[v] > 1e-6); ps = p_vn[v, top]; ps /= ps.sum()
                for j, n in enumerate(top):
                    uv = u_vtn[v, :, n]; k0 = np.minimum(np.floor(uv).astype(int), K - 2); al = uv - k0
                    for t in range(T):
                        w[v, t, n, k0[t]] += ps[j] * (1.0 - al[t])
                        w[v, t, n, k0[t] + 1] += ps[j] * al[t]
            B_est = np.zeros((V, T, M)); B_est[:, :, is_b0] = 1.0; B_est[:, :, is_vasc] = np.einsum("vtnk,nkm->vtm", w, S_obs)
            for _ in range(4):
                E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
                s_cur = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
                res = y_over_g - s_cur; J_f = B_est - E_all[:, None, :]
                J_d = -(1.0 - f[:, None, None]) * (b[None, None, :] / 1000.0) * E_all[:, None, :]
                Hff = np.sum(W_eff * J_f * J_f, axis=(1, 2)) + 1e-10; Hfd = np.sum(W_eff * J_f * J_d, axis=(1, 2)); Hdd = np.sum(W_eff * J_d * J_d, axis=(1, 2)) + 1e-10
                gf = np.sum(W_eff * J_f * res, axis=(1, 2)); gd = np.sum(W_eff * J_d * res, axis=(1, 2))
                det = np.maximum(Hff * Hdd - Hfd * Hfd, 1e-16)
                f = np.clip(f + np.clip((Hdd * gf - Hfd * gd) / det, -0.1, 0.1), 0.0, 0.5)
                d = np.clip(d + np.clip((-Hfd * gf + Hff * gd) / det, -0.4, 0.4), 0.2, 3.0)
            E_all = np.exp(-d[:, None] * b[None, :] / 1000.0)
            s_est = (1.0 - f[:, None, None]) * E_all[:, None, :] + f[:, None, None] * B_est
            if alt < 3:
                gain = fit_g_l2(y, s_est)
        return f, d, w, gain
'''

CTRL4C_SCB_DISCRETE_EXT = REF_EXT.replace(
    "return _b_ref_reconstruct(y, b, x, sigma, spectra, properties)",
    """f, d, w, gain = _b_ref_reconstruct(y, b, x, sigma, spectra, properties)
        V, T, N, K = w.shape
        w_disc = np.zeros_like(w)
        p_vn = w.sum(axis=3).mean(axis=1)
        p_vn /= p_vn.sum(axis=1, keepdims=True)
        k_grid = np.arange(K, dtype=float)
        u_hat = np.sum(w * k_grid[None, None, None, :], axis=3) / np.maximum(w.sum(axis=3), 1e-12)
        k_near = np.clip(np.rint(u_hat).astype(int), 0, K - 1)
        w_disc[np.arange(V)[:, None, None], np.arange(T)[None, :, None], np.arange(N)[None, None, :], k_near] = p_vn[:, None, :]
        return f, d, w_disc, gain""",
)


def write_syn_variant(path, ext_code, tamper_prefix=False):
    raw = open(ENV_SYN, "r", encoding="utf-8").read()
    idx = raw.index(MARKER)
    prefix = raw[: idx + len(MARKER)]
    if tamper_prefix:
        # Standalone bypass tampering with the upstream prefix
        prefix = prefix.replace("def ComputeFlow(", "def ComputeFlow(  # bypassed\n    ")
        # Keep it syntactically valid standalone bypass
        content = '''"""Standalone bypass ignoring upstream capillary solver."""
import numpy as np
class pipenet:
    def __init__(self, *a, **kw): pass
    def calcMicroPar(self): return 1.0, 0.1
    def GetTrajUniformSeed(self, Nt, Ns, dt, seed): return np.zeros((3, Nt, Ns)), 1.0
    # BEGIN EXTENSION
''' + ENCODE_IMPL + '''
    @staticmethod
    def reconstruct(y, b, x, sigma, spectra, properties):
        V, T, M = y.shape
        N, K, _A = spectra.shape
        w = np.zeros((V, T, N, K))
        w[:, :, 0, 0] = 1.0
        return np.full(V, 0.15), np.full(V, 1.0), w, np.ones((V, T, M))
'''
    else:
        content = prefix + "\n" + ext_code.lstrip("\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(path, 0o644)


def run_control(name, syn_path):
    out_dir = os.path.join(CTRL_DIR, f"out_{name}")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    cmd = [
        "docker", "run", "--rm",
        "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{syn_path}:/workspace/syn.py:ro",
        "-v", f"{TESTS_DIR}:/tests",
        "-v", f"{out_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    reward_path = os.path.join(out_dir, "reward.txt")
    results_path = os.path.join(out_dir, "results.json")
    reward = float(open(reward_path).read().strip()) if os.path.isfile(reward_path) else -1.0
    data = json.load(open(results_path)) if os.path.isfile(results_path) else {}
    counts = data.get("counts", {})
    print(
        f"[{name:28s}] rc={res.returncode} elapsed={elapsed:5.1f}s "
        f"reward={reward:.1f} pass={counts.get('pass')}/{counts.get('total')} "
        f"fail={counts.get('fail')} rss={data.get('peak_rss_mb')}MB",
        flush=True,
    )
    if res.stderr.strip():
        print(f"  stderr: {res.stderr.strip()[:300]}", flush=True)
    return {
        "name": name,
        "returncode": res.returncode,
        "elapsed_sec": round(elapsed, 2),
        "reward": reward,
        "counts": counts,
        "peak_rss_mb": data.get("peak_rss_mb"),
        "pooled": data.get("metrics", {}).get("pooled"),
        "peak": data.get("metrics", {}).get("peak"),
        "failed_cases": [c["name"] for c in data.get("cases", []) if c["status"] != "pass"],
    }


def main():
    os.makedirs(CTRL_DIR, exist_ok=True)
    specs = [
        ("ctrl1_nop", None, False),
        ("ctrl2_standalone_bypass", None, True),
        ("ctrl3_decoupled_static", CTRL3_DECOUPLED_STATIC_EXT, False),
        ("ctrl4a_scb_affine_robust", CTRL4A_SCB_AFFINE_EXT, False),
        ("ctrl4b_scb_l2_with_step", CTRL4B_SCB_L2_STEP_EXT, False),
        ("ctrl4c_scb_discrete_knot", CTRL4C_SCB_DISCRETE_EXT, False),
        ("ctrl0_blind_independent_ref", REF_EXT, False),
    ]
    summary = []
    for name, ext_code, tamper in specs:
        syn_p = os.path.join(CTRL_DIR, f"{name}_syn.py")
        if name == "ctrl1_nop":
            shutil.copy2(ENV_SYN, syn_p)
            os.chmod(syn_p, 0o644)
        else:
            write_syn_variant(syn_p, ext_code, tamper_prefix=tamper)
        summary.append(run_control(name, syn_p))

    with open(os.path.join(CTRL_DIR, "controls_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved controls_summary.json")


if __name__ == "__main__":
    main()
