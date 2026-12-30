
import numpy as np
import scipy.linalg
import torch


def trilinear_sample_3d(vol, px, py, pz):
    D, H, W = vol.shape
    px = np.clip(px, 0.0, D - 1.0)
    py = np.clip(py, 0.0, H - 1.0)
    pz = np.clip(pz, 0.0, W - 1.0)
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    z0 = np.floor(pz).astype(np.int64)
    x1 = np.minimum(x0 + 1, D - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    z1 = np.minimum(z0 + 1, W - 1)
    fx = px - x0; wx0 = 1.0 - fx; wx1 = fx
    fy = py - y0; wy0 = 1.0 - fy; wy1 = fy
    fz = pz - z0; wz0 = 1.0 - fz; wz1 = fz
    return (
        wx0 * wy0 * wz0 * vol[x0, y0, z0]
        + wx0 * wy0 * wz1 * vol[x0, y0, z1]
        + wx0 * wy1 * wz0 * vol[x0, y1, z0]
        + wx0 * wy1 * wz1 * vol[x0, y1, z1]
        + wx1 * wy0 * wz0 * vol[x1, y0, z0]
        + wx1 * wy0 * wz1 * vol[x1, y0, z1]
        + wx1 * wy1 * wz0 * vol[x1, y1, z0]
        + wx1 * wy1 * wz1 * vol[x1, y1, z1]
    )


def trilinear_with_grad(vol, px, py, pz):
    val = trilinear_sample_3d(vol, px, py, pz)
    eps = 1e-4
    gx = (trilinear_sample_3d(vol, px + eps, py, pz) - trilinear_sample_3d(vol, px - eps, py, pz)) / (2.0 * eps)
    gy = (trilinear_sample_3d(vol, px, py + eps, pz) - trilinear_sample_3d(vol, px, py - eps, pz)) / (2.0 * eps)
    gz = (trilinear_sample_3d(vol, px, py, pz + eps) - trilinear_sample_3d(vol, px, py, pz - eps)) / (2.0 * eps)
    return val, gx, gy, gz


def gp_cov(nh, tr, amp, tau):
    idx = np.arange(nh, dtype=np.float64)
    dt = (idx[:, None] - idx[None, :]) * tr
    return (amp ** 2) * (np.exp(-0.5 * (dt / tau) ** 2) + 1e-4 * np.eye(nh))


def pack_patch_output(vol_mod, B_dhwt, N_dhwt):
    bt = torch.from_numpy(np.ascontiguousarray(B_dhwt, dtype=np.float64)).unsqueeze(0).unsqueeze(0)
    nt = torch.from_numpy(np.ascontiguousarray(N_dhwt, dtype=np.float64)).unsqueeze(0).unsqueeze(0)
    return torch.cat([vol_mod.patchify(bt), vol_mod.patchify(nt)], dim=0)


def solve_linear_horizon(y_resid, W_maps, coil_flat, drift, wt, sd, prior_covs, nh, n_iters=4):
    E, V, _ = y_resid.shape
    K = W_maps.shape[3]
    J_c = coil_flat.shape[1]
    P = drift.shape[0]
    n_a = K * nh
    n_g = E * J_c * P
    dim = n_a + n_g

    P0 = np.zeros((dim, dim), dtype=np.float64)
    for k in range(K):
        cf = scipy.linalg.cho_factor(prior_covs[k])
        inv_C = scipy.linalg.cho_solve(cf, np.eye(nh))
        P0[k * nh:(k + 1) * nh, k * nh:(k + 1) * nh] = 0.5 * (inv_C + inv_C.T)
    P0[n_a:, n_a:] = np.eye(n_g)

    obs_w = np.isfinite(y_resid[:, :, :nh]).astype(np.float64)
    x = np.zeros(dim, dtype=np.float64)
    for it in range(n_iters):
        A_mat = P0.copy()
        b_vec = np.zeros(dim, dtype=np.float64)
        for e in range(E):
            inv_var = 1.0 / (sd[e] ** 2)
            g_off = n_a + e * J_c * P
            for s in range(nh):
                w_es = obs_w[e, :, s]
                valid = w_es > 1e-8
                if not np.any(valid):
                    continue
                w_v = w_es[valid] * inv_var
                y_v = y_resid[e, valid, s]
                wt_v = wt[valid]
                Wm = W_maps[e, s, valid, :]
                D_v = (coil_flat[valid, :, None] * drift[None, :, s]).reshape(-1, J_c * P)
                if s == 0:
                    X_loc = np.hstack([Wm, D_v])
                    idx_arr = np.array([k * nh for k in range(K)] + list(range(g_off, g_off + J_c * P)))
                else:
                    X_loc = np.hstack([Wm * (1.0 - wt_v)[:, None], Wm * wt_v[:, None], D_v])
                    idx_arr = np.array(
                        [k * nh + s for k in range(K)]
                        + [k * nh + (s - 1) for k in range(K)]
                        + list(range(g_off, g_off + J_c * P))
                    )
                Xw = X_loc * w_v[:, None]
                A_mat[np.ix_(idx_arr, idx_arr)] += X_loc.T @ Xw
                b_vec[idx_arr] += Xw.T @ y_v
        A_mat = 0.5 * (A_mat + A_mat.T)
        x = scipy.linalg.cho_solve(scipy.linalg.cho_factor(A_mat), b_vec)
        if it + 1 < n_iters:
            a_cur = x[:n_a].reshape(K, nh)
            g_cur = x[n_a:].reshape(E, J_c, P)
            for e in range(E):
                for s in range(nh):
                    valid = np.isfinite(y_resid[e, :, s])
                    if not np.any(valid):
                        obs_w[e, :, s] = 0.0
                        continue
                    wt_v = wt[valid]
                    Wm = W_maps[e, s, valid, :]
                    if s == 0:
                        pred_f = Wm @ a_cur[:, 0]
                    else:
                        pred_f = (1.0 - wt_v) * (Wm @ a_cur[:, s]) + wt_v * (Wm @ a_cur[:, s - 1])
                    pred_d = (coil_flat[valid] @ g_cur[e]) @ drift[:, s]
                    r = (y_resid[e, valid, s] - pred_f - pred_d) / sd[e]
                    med_abs = np.median(np.abs(r))
                    frame_w = 1.0 if med_abs < 1.8 else (1.0 / (1.0 + ((med_abs - 1.5) / 0.5) ** 4))
                    vox_w = 1.0 / (1.0 + (r / 2.5) ** 2)
                    obs_w[e, valid, s] = frame_w * vox_w
    return x[:n_a].reshape(K, nh), x[n_a:].reshape(E, J_c, P)

def estimate_frame_delta_psi(y_t, anat, b0_basis, b0_motion, b0_amp, pe_scale, sd, d_init, psi_init, ii, jj, zz):
    """Joint framewise robust Gauss-Newton for (delta_t, psi_t) using A0 + alternating PE + 100 ln J."""
    E, D, H, W = y_t.shape
    R = b0_basis.shape[0]
    dj_b0 = np.gradient(b0_basis, axis=2)
    theta = np.concatenate([np.clip(d_init, -1.95, 1.95), psi_init.copy()])
    dim = 3 + R
    for it in range(7):
        d = theta[:3]
        psi = theta[3:]
        w = np.einsum("r,rdhw->dhw", psi, b0_basis)
        djw = np.einsum("r,rdhw->dhw", psi, dj_b0)
        # Prior on eta = psi - b0_motion @ d ~ N(0, diag(b0_amp^2))
        P0 = np.zeros((dim, dim), dtype=np.float64)
        g0 = np.zeros(dim, dtype=np.float64)
        # weak prior on d toward d_init
        P0[:3, :3] += np.eye(3) * 0.5
        g0[:3] -= 0.5 * (d - d_init)
        for r in range(R):
            iv = 1.0 / (b0_amp[r] ** 2 + 1e-6)
            vec = np.zeros(dim)
            vec[:3] = -b0_motion[r]
            vec[3 + r] = 1.0
            eta_r = psi[r] - b0_motion[r] @ d
            P0 += iv * np.outer(vec, vec)
            g0 -= iv * eta_r * vec
        JTJ = P0
        JTr = g0
        n_valid = 0
        for e in range(E):
            valid = np.isfinite(y_t[e])
            if not np.any(valid):
                continue
            n_valid += int(valid.sum())
            pe = pe_scale[e]
            px = ii + d[0]
            py = jj + d[1] + pe * w
            pz = zz + d[2]
            Sa, gx, gy, gz = trilinear_with_grad(anat, px, py, pz)
            Jdet = np.clip(1.0 + pe * djw, 0.1, 10.0)
            pred = (Sa - anat) + 100.0 * np.log(Jdet)
            res = y_t[e] - pred
            rv = res[valid]
            med = np.median(np.abs(rv))
            fw = 1.0 if med < 3.0 * sd[e] else 1.0 / (1.0 + ((med / sd[e] - 2.5) / 1.5) ** 4)
            vw = fw / (1.0 + (rv / (3.0 * sd[e])) ** 2) / (sd[e] ** 2)
            Jmat = np.empty((rv.size, dim), dtype=np.float64)
            Jmat[:, 0] = gx[valid]
            Jmat[:, 1] = gy[valid]
            Jmat[:, 2] = gz[valid]
            for r in range(R):
                Jmat[:, 3 + r] = gy[valid] * (pe * b0_basis[r][valid]) + 100.0 * (pe * dj_b0[r][valid]) / Jdet[valid]
            Jw = Jmat * vw[:, None]
            JTJ += Jmat.T @ Jw
            JTr += Jw.T @ rv
        if n_valid < 8:
            break
        step = np.linalg.solve(JTJ + np.eye(dim) * 1e-6, JTr)
        step[:3] = np.clip(step[:3], -0.4, 0.4)
        step[3:] = np.clip(step[3:], -0.5, 0.5)
        theta = theta + step
        theta[:3] = np.clip(theta[:3], -1.95, 1.95)
        if np.max(np.abs(step)) < 1e-4:
            break
    return theta[:3], theta[3:]


def decode_strong_0lag_full(vol_mod, y, packet):
    """Strong competent FULL-PHYSICS 0-lag causal filter: estimates delta + full psi (incl. eta) + Jacobian + drift + robust IRLS, but uses lag=0."""
    y_np = y.numpy()
    E, D, H, W, T = y_np.shape
    maps = packet["maps"]
    K = maps.shape[0]
    M = int(packet["split"])
    te = packet["te"]
    tr = float(packet["tr"])
    timing = packet["timing"]
    anat = packet["anat"]
    b0_basis = packet["b0_basis"]
    b0_motion = packet["b0_motion"]
    b0_amp = packet["b0_amp"]
    pe_scale = packet["pe_scale"]
    coil = packet["coil"]
    drift = packet["drift"]
    sd = packet["sd"]
    design = packet["design"]
    amp = packet["amp"]
    tau = packet["tau"]
    V = D * H * W
    R = b0_basis.shape[0]
    ii, jj, zz = np.meshgrid(np.arange(D, dtype=np.float64), np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    wt = np.broadcast_to(timing[None, None, :], (D, H, W)).reshape(-1)
    dj_b0 = np.gradient(b0_basis, axis=2)
    coil_flat = coil.reshape(coil.shape[0], V).T

    d_est = np.zeros((T, 3), dtype=np.float64)
    psi_est = np.zeros((T, R), dtype=np.float64)
    for t in range(T):
        di = d_est[t - 1] if t > 0 else np.zeros(3)
        pi = psi_est[t - 1] if t > 0 else np.zeros(R)
        d_est[t], psi_est[t] = estimate_frame_delta_psi(
            y_np[..., t], anat, b0_basis, b0_motion, b0_amp, pe_scale, sd, di, pi, ii, jj, zz
        )

    y_resid = np.empty((E, V, T), dtype=np.float64)
    W_maps = np.empty((E, T, V, K), dtype=np.float64)
    for t in range(T):
        w_t = np.einsum("r,rdhw->dhw", psi_est[t], b0_basis)
        djw_t = np.einsum("r,rdhw->dhw", psi_est[t], dj_b0)
        for e in range(E):
            sc = np.array([(te[e] / 30.0) if k < M else 1.0 for k in range(K)])
            px = ii + d_est[t, 0]
            py = jj + d_est[t, 1] + pe_scale[e] * w_t
            pz = zz + d_est[t, 2]
            Se_A = trilinear_sample_3d(anat, px, py, pz)
            J_et = np.clip(1.0 + pe_scale[e] * djw_t, 0.1, 10.0)
            y_resid[e, :, t] = (y_np[e, ..., t] - (Se_A - anat) - 100.0 * np.log(J_et)).reshape(-1)
            for k in range(K):
                W_maps[e, t, :, k] = trilinear_sample_3d(maps[k], px, py, pz).reshape(-1) * sc[k]

    a_hat = np.zeros((K, T), dtype=np.float64)
    # 0-lag causal filtering: horizon h = t
    for t in range(T):
        nh = t + 1
        prior_covs = [design[k, :nh, :] @ design[k, :nh, :].T + gp_cov(nh, tr, amp[k], tau[k]) for k in range(K)]
        ah, _ = solve_linear_horizon(y_resid[:, :, :nh], W_maps[:, :nh], coil_flat, drift[:, :nh], wt, sd, prior_covs, nh, n_iters=4)
        a_hat[:, t] = ah[:, t]
    B = np.einsum("mt,mdhw->dhwt", a_hat[:M], maps[:M])
    N = np.einsum("mt,mdhw->dhwt", a_hat[M:], maps[M:])
    return pack_patch_output(vol_mod, B, N)
