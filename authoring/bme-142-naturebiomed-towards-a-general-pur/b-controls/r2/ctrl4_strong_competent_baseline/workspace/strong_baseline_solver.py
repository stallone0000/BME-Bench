"""Strong competent classical/decoupled causal baseline."""
import numpy as np


def _interp1d_clamped(f, u):
    w = f.shape[0]
    u_c = np.clip(u, 0.0, w - 1.0)
    i0 = np.floor(u_c).astype(np.int64)
    i1 = np.minimum(i0 + 1, w - 1)
    frac = u_c - i0
    return (1.0 - frac) * f[i0] + frac * f[i1]


def _trilinear(vol, px, py, pz):
    D, H, W = vol.shape
    px_c = np.clip(px, 0.0, D - 1.0)
    py_c = np.clip(py, 0.0, H - 1.0)
    pz_c = np.clip(pz, 0.0, W - 1.0)
    x0 = np.floor(px_c).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    fx = px_c - x0
    y0 = np.floor(py_c).astype(np.int64)
    y1 = np.minimum(y0 + 1, H - 1)
    fy = py_c - y0
    z0 = np.floor(pz_c).astype(np.int64)
    z1 = np.minimum(z0 + 1, W - 1)
    fz = pz_c - z0
    c00 = vol[x0, y0, z0] * (1.0 - fz) + vol[x0, y0, z1] * fz
    c01 = vol[x0, y1, z0] * (1.0 - fz) + vol[x0, y1, z1] * fz
    c10 = vol[x1, y0, z0] * (1.0 - fz) + vol[x1, y0, z1] * fz
    c11 = vol[x1, y1, z0] * (1.0 - fz) + vol[x1, y1, z1] * fz
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fx) + c1 * fx


def solve_strong_competent(y_np, packet):
    D, H, W, T = map(int, packet["shape"])
    E = 3
    maps = np.asarray(packet["maps"], dtype=np.float64)
    K = maps.shape[0]
    M = int(packet["split"])
    te_r = np.asarray(packet["te"], dtype=np.float64) / 30.0
    tr = float(packet["tr"])
    timing = np.asarray(packet["timing"], dtype=np.float64)
    t1 = np.asarray(packet["t1"], dtype=np.float64)
    flip = np.asarray(packet["flip"], dtype=np.float64)
    mix = np.asarray(packet["mix"], dtype=np.float64)
    delta_nav = np.asarray(packet["delta"], dtype=np.float64)
    nav_drift = np.asarray(packet["nav_drift"], dtype=np.float64)
    nav_sd = np.asarray(packet["nav_sd"], dtype=np.float64)
    anat = np.asarray(packet["anat"], dtype=np.float64)
    b0_basis = np.asarray(packet["b0_basis"], dtype=np.float64)
    b0_motion = np.asarray(packet["b0_motion"], dtype=np.float64)
    pe_scale = np.asarray(packet["pe_scale"], dtype=np.float64)
    design = np.asarray(packet["design"], dtype=np.float64)
    amp = np.asarray(packet["amp"], dtype=np.float64)
    tau = np.asarray(packet["tau"], dtype=np.float64)
    coil = np.asarray(packet["coil"], dtype=np.float64)
    drift = np.asarray(packet["drift"], dtype=np.float64)
    sd = np.asarray(packet["sd"], dtype=np.float64)

    J_dim = coil.shape[0]
    P_dim = drift.shape[0]
    U_dim = nav_drift.shape[0]
    G_dim = E * J_dim * P_dim
    V_vox = D * H * W

    # Precompute causal GP+design prior covariances Sigma_c[k, :T, :T]
    idx = np.arange(T, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    Sigma_c = np.zeros((K, T, T), dtype=np.float64)
    for k in range(K):
        Sig_u = (amp[k] ** 2) * (np.exp(-0.5 * (dt / tau[k]) ** 2) + 0.0001 * np.eye(T))
        Sigma_c[k] = design[k] @ design[k].T + Sig_u

    # Precompute coordinate grids
    ii, jj, zz = np.meshgrid(
        np.arange(D, dtype=np.float64),
        np.arange(H, dtype=np.float64),
        np.arange(W, dtype=np.float64),
        indexing="ij",
    )
    wt_flat = np.broadcast_to(timing[None, None, :], (D, H, W)).ravel()
    j_p = (np.arange(H) + H // 2) % H
    z_p = (np.arange(W) + W // 2) % W
    coil_flat = coil.reshape(J_dim, V_vox)

    # Bloch state (nominal b = 0)
    a0 = 0.85
    E_q = np.exp(-tr / t1)
    m0 = (1.0 - E_q) / (1.0 - E_q * np.cos(a0))
    m_state = m0.copy()
    q_idx = np.arange(W, dtype=np.float64)

    # Causal navigator robust tracker (EWMA + spike clip)
    delta_hat = np.zeros((T, 3), dtype=np.float64)
    # Information accumulator over [G (G_dim), c (K*T)]
    tot_dim = G_dim + K * T
    P_obs = np.zeros((tot_dim, tot_dim), dtype=np.float64)
    b_obs = np.zeros(tot_dim, dtype=np.float64)
    c_hat = np.zeros((K, T), dtype=np.float64)
    g_hat = np.zeros(G_dim, dtype=np.float64)

    for t in range(T):
        # 1. Causal navigator estimate (shrinkage against nav_drift + robust jump damping)
        if t == 0:
            # Shrink initial nav slightly toward 0 using nav_drift variance
            nd0 = nav_drift[:, 0]
            var_d = float(np.sum(nd0 ** 2))
            shrink = 1.0 / (1.0 + var_d / max(0.35, 1e-6))
            delta_hat[0] = np.clip(delta_nav[0] * shrink, -2.0, 2.0)
        else:
            raw_step = delta_nav[t] - delta_nav[t - 1]
            # Clip extreme navigator spikes (> 0.65 vox) via Huber-like damping
            nrm = float(np.linalg.norm(raw_step))
            if nrm > 0.65:
                raw_step = raw_step * (0.65 / nrm)
            # Mild EWMA toward previous estimate + dampened increment
            cand = 0.85 * (delta_hat[t - 1] + raw_step) + 0.15 * delta_nav[t]
            delta_hat[t] = np.clip(cand, -2.0, 2.0)

        # 2. Nominal Bloch spin history using delta_hat[t, 2] and b = 0
        d_z = delta_hat[t, 2]
        a_q = _interp1d_clamped(flip[:, t], q_idx - d_z)
        R_q = 100.0 * np.log((m_state * np.sin(a_q)) / (m0 * np.sin(a0)))
        m_state = 1.0 - E_q + E_q * m_state * np.cos(a_q)
        S_t = _interp1d_clamped(R_q, q_idx + d_z)  # (W,)

        # 3. Coupled motion B0 field psi = b0_motion @ delta_hat[t] (no residual eta)
        psi_t = b0_motion @ delta_hat[t]
        w_t = np.einsum("rdhw,r->dhw", b0_basis, psi_t)
        dw_dj = np.gradient(w_t, axis=1)

        t_prev = max(t - 1, 0)
        # Predict prior drift & F at frame t for Huber weighting
        c_prev_vec = c_hat[:, t_prev] if t > 0 else np.zeros(K)
        for e in range(E):
            ye = y_np[e, :, :, :, t]
            ok = np.isfinite(ye)
            if not np.any(ok):
                continue
            J_et = np.clip(1.0 + pe_scale[e] * dw_dj, 0.15, 5.0)
            px = ii + delta_hat[t, 0]
            py = jj + delta_hat[t, 1] + pe_scale[e] * w_t
            pz = zz + delta_hat[t, 2]
            Se_A0 = _trilinear(anat, px, py, pz)

            # Nominal leakage l with h = 0
            l_et = 0.35 / (1.0 + np.exp(-mix[e, t]))
            D0 = J_et * np.exp((Se_A0 + S_t[None, None, :]) / 100.0)
            D0_p = D0[:, j_p[:, None], z_p[None, :]]
            Y0 = (1.0 - l_et) * D0 + l_et * D0_p
            C0 = 100.0 * np.log(np.maximum(Y0, 1e-12)) - anat
            w_self = (1.0 - l_et) * D0 / np.maximum(Y0, 1e-12)
            w_part = 1.0 - w_self

            # Warped spatial maps
            W_maps = np.zeros((K, D, H, W), dtype=np.float64)
            for k in range(K):
                W_maps[k] = _trilinear(maps[k], px, py, pz)
            W_maps[:M] *= te_r[e]
            W_maps_p = W_maps[:, :, j_p[:, None], z_p[None, :]]
            W_mix = (w_self[None, ...] * W_maps + w_part[None, ...] * W_maps_p).reshape(K, V_vox)

            # Receiver drift design matrix for echo e at frame t: J_dim * P_dim columns
            # Column (j, p) is coil[j, v] * drift[p, t]
            D_et = (coil_flat[:, None, :] * drift[None, :, t : t + 1]).reshape(J_dim * P_dim, V_vox)
            g_sl = slice(e * J_dim * P_dim, (e + 1) * J_dim * P_dim)

            ok_f = ok.ravel()
            res_raw = (ye - C0).ravel()[ok_f]
            # Per-voxel Huber weight using previous prediction
            pred_init = (D_et[:, ok_f].T @ g_hat[g_sl]) + (W_mix[:, ok_f].T @ c_prev_vec)
            err_init = np.abs(res_raw - pred_init)
            huber_c = 2.5 * sd[e]
            w_hub = np.where(err_init <= huber_c, 1.0, huber_c / np.maximum(err_init, 1e-9))
            iv = w_hub / (sd[e] ** 2)

            Dm = D_et[:, ok_f]
            Wm = W_mix[:, ok_f]
            wt_m = wt_flat[ok_f]

            # Accumulate normal equations for [g_sl, c_cur, c_prv]
            Dm_w = Dm * iv[None, :]
            P_obs[g_sl, g_sl] += Dm_w @ Dm.T
            b_obs[g_sl] += Dm_w @ res_raw

            if t == 0:
                sl0 = slice(G_dim, G_dim + K)
                Wm_w = Wm * iv[None, :]
                P_obs[sl0, sl0] += Wm_w @ Wm.T
                P_gc = Dm_w @ Wm.T
                P_obs[g_sl, sl0] += P_gc
                P_obs[sl0, g_sl] += P_gc.T
                b_obs[sl0] += Wm_w @ res_raw
            else:
                H_cur = Wm * (1.0 - wt_m)[None, :]
                H_prv = Wm * wt_m[None, :]
                sl_c = slice(G_dim + t * K, G_dim + (t + 1) * K)
                sl_p = slice(G_dim + t_prev * K, G_dim + (t_prev + 1) * K)
                Hc_w = H_cur * iv[None, :]
                Hp_w = H_prv * iv[None, :]
                P_obs[sl_c, sl_c] += Hc_w @ H_cur.T
                P_obs[sl_p, sl_p] += Hp_w @ H_prv.T
                P_cp = Hc_w @ H_prv.T
                P_obs[sl_c, sl_p] += P_cp
                P_obs[sl_p, sl_c] += P_cp.T
                P_gc = Dm_w @ H_cur.T
                P_gp = Dm_w @ H_prv.T
                P_obs[g_sl, sl_c] += P_gc
                P_obs[sl_c, g_sl] += P_gc.T
                P_obs[g_sl, sl_p] += P_gp
                P_obs[sl_p, g_sl] += P_gp.T
                b_obs[sl_c] += Hc_w @ res_raw
                b_obs[sl_p] += Hp_w @ res_raw

        # Solve causal posterior for [G, c[:, 0..t]]
        nt = t + 1
        dim = G_dim + nt * K
        P_tot = P_obs[:dim, :dim].copy()
        # Standard normal prior on G
        P_tot[np.arange(G_dim), np.arange(G_dim)] += 1.0
        for k in range(K):
            inv_S = np.linalg.inv(Sigma_c[k, :nt, :nt])
            idx_k = G_dim + np.arange(nt) * K + k
            P_tot[np.ix_(idx_k, idx_k)] += inv_S
        sol = np.linalg.solve(P_tot, b_obs[:dim])
        g_hat = sol[:G_dim]
        c_hat[:, t] = sol[G_dim + t * K : G_dim + (t + 1) * K]

    B = np.einsum("mt,mdhw->dhwt", c_hat[:M], maps[:M])
    N = np.einsum("nt,ndhw->dhwt", c_hat[M:], maps[M:])
    return np.stack([B, N], axis=0)
