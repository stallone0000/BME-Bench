"""Strong competent Round 1 baseline: strictly causal (L=2) two-stage decoupled registration + causal linear MAP with readout-group screening."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr

CAUSAL_LAG = 2


def _trilinear_only(vol, coords):
    D, H, W = vol.shape[-3:]
    xc = np.clip(coords[0], 0.0, D - 1.0)
    yc = np.clip(coords[1], 0.0, H - 1.0)
    zc = np.clip(coords[2], 0.0, W - 1.0)
    x0 = np.minimum(np.floor(xc).astype(np.int64), D - 2)
    y0 = np.minimum(np.floor(yc).astype(np.int64), H - 2)
    z0 = np.minimum(np.floor(zc).astype(np.int64), W - 2)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    wx, wy, wz = xc - x0, yc - y0, zc - z0
    wx0, wy0, wz0 = 1.0 - wx, 1.0 - wy, 1.0 - wz
    c00 = vol[..., x0, y0, z0] * wx0 + vol[..., x1, y0, z0] * wx
    c01 = vol[..., x0, y0, z1] * wx0 + vol[..., x1, y0, z1] * wx
    c10 = vol[..., x0, y1, z0] * wx0 + vol[..., x1, y1, z0] * wx
    c11 = vol[..., x0, y1, z1] * wx0 + vol[..., x1, y1, z1] * wx
    return (c00 * wy0 + c10 * wy) * wz0 + (c01 * wy0 + c11 * wy) * wz


def _trilinear_val_and_grad(vol, coords):
    D, H, W = vol.shape[-3:]
    x, y, z = coords[0], coords[1], coords[2]
    in_x = (x >= 0.0) & (x <= D - 1.0)
    in_y = (y >= 0.0) & (y <= H - 1.0)
    in_z = (z >= 0.0) & (z <= W - 1.0)
    xc = np.clip(x, 0.0, D - 1.0)
    yc = np.clip(y, 0.0, H - 1.0)
    zc = np.clip(z, 0.0, W - 1.0)
    x0 = np.minimum(np.floor(xc).astype(np.int64), D - 2)
    y0 = np.minimum(np.floor(yc).astype(np.int64), H - 2)
    z0 = np.minimum(np.floor(zc).astype(np.int64), W - 2)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    wx, wy, wz = xc - x0, yc - y0, zc - z0
    wx0, wy0, wz0 = 1.0 - wx, 1.0 - wy, 1.0 - wz
    a000 = vol[..., x0, y0, z0]; a001 = vol[..., x0, y0, z1]
    a010 = vol[..., x0, y1, z0]; a011 = vol[..., x0, y1, z1]
    a100 = vol[..., x1, y0, z0]; a101 = vol[..., x1, y0, z1]
    a110 = vol[..., x1, y1, z0]; a111 = vol[..., x1, y1, z1]
    c00 = a000 * wx0 + a100 * wx; c01 = a001 * wx0 + a101 * wx
    c10 = a010 * wx0 + a110 * wx; c11 = a011 * wx0 + a111 * wx
    c0 = c00 * wy0 + c10 * wy; c1 = c01 * wy0 + c11 * wy
    val = c0 * wz0 + c1 * wz
    gx = ((a100 - a000) * wy0 * wz0 + (a101 - a001) * wy0 * wz + (a110 - a010) * wy * wz0 + (a111 - a011) * wy * wz) * in_x
    gy = ((a010 - a000) * wx0 * wz0 + (a011 - a001) * wx0 * wz + (a110 - a100) * wx * wz0 + (a111 - a101) * wx * wz) * in_y
    gz = (c1 - c0) * in_z
    return val, gx, gy, gz


def _gp_precision_blocks(amp, tau, tr, n_t, design=None):
    idx = np.arange(n_t, dtype=np.float64)
    lag = (idx[:, None] - idx[None, :]) * tr
    eye = np.eye(n_t, dtype=np.float64)
    blocks = []
    for k in range(len(amp)):
        C = (amp[k] ** 2) * (np.exp(-0.5 * (lag / tau[k]) ** 2) + 1e-4 * eye)
        if design is not None:
            dk = design[k, :n_t, :]
            C = C + dk @ dk.T
        P = cho_solve(cho_factor(C, check_finite=False), eye, check_finite=False)
        blocks.append(0.5 * (P + P.T))
    return blocks


def recover(y, packet):
    """Causal two-stage decoupled baseline:
    Stage 1: Framewise robust registration of y to anat + B0 + Jacobian (with coil projection on coarse init).
    Stage 2: Causal linear MAP over (x, G) with spike + echo-frame readout-group screening.
    """
    maps = packet["maps"]
    anat = packet["anat"]
    b0_basis = packet["b0_basis"]
    b0_motion = packet["b0_motion"]
    pe_scale = packet["pe_scale"]
    coil = packet["coil"]
    drift_full = packet["drift"]
    delta_nav_full = packet["delta"]
    timing = packet["timing"]
    te = packet["te"]
    tr = float(packet["tr"])
    sd = packet["sd"]
    M = int(packet["split"])

    K, D, H, W = maps.shape
    T = y.shape[-1]
    V = D * H * W
    if not np.isfinite(y).any():
        return np.zeros((2, D, H, W, T), dtype=np.float64)

    J_c = coil.shape[0]
    P_c = drift_full.shape[0]
    L_drift = J_c * P_c
    R = b0_basis.shape[0]
    db0_dj = np.gradient(b0_basis, axis=2)
    b0_flat = b0_basis.reshape(R, V)
    db0_flat = db0_dj.reshape(R, V)
    b0_amp = packet["b0_amp"]
    anat_flat = anat.ravel()
    coil_flat = coil.reshape(J_c, V).T
    timing_flat = np.broadcast_to(timing, (D, H, W)).ravel()
    grid_pts = np.indices((D, H, W), dtype=np.float64).reshape(3, V)
    echo_scale = np.ones((3, K), dtype=np.float64)
    echo_scale[:, :M] = te[:, None] / 30.0

    g1 = np.linspace(-1.5, 1.5, 4)
    cand_grid = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), axis=-1).reshape(-1, 3)

    y_flat = y.reshape(3, V, T)
    obs_all = np.isfinite(y_flat)

    delta_est = np.zeros((T, 3), dtype=np.float64)
    eta_est = np.zeros((T, R), dtype=np.float64)
    x_out = np.zeros((T, K), dtype=np.float64)
    lin_groups = {}  # (e, t) -> (m_s, X_G, yt, v_idx)

    def register_frame(t):
        if not np.any(obs_all[:, :, t]):
            delta_est[t] = delta_est[t - 1] if t > 0 else np.clip(delta_nav_full[0], -1.8, 1.8)
            eta_est[t] = eta_est[t - 1] * 0.7 if t > 0 else np.zeros(R)
            return
        # Coarse coil-projected 3D search
        cands = cand_grid if t == 0 else np.vstack([delta_est[t - 1:t], cand_grid])
        C = len(cands)
        eloss = []
        for e in range(3):
            idx = np.flatnonzero(obs_all[e, :, t])
            if len(idx) < 4:
                continue
            pe = pe_scale[e]
            psi_c = cands @ b0_motion.T
            w_c = psi_c @ b0_flat[:, idx]
            dw_c = psi_c @ db0_flat[:, idx]
            J_c_arr = 1.0 + pe * dw_c
            okJ = np.all(J_c_arr > 0.25, axis=1)
            cx = grid_pts[0, idx][None, :] + cands[:, 0:1]
            cy = grid_pts[1, idx][None, :] + cands[:, 1:2] + pe * w_c
            cz = grid_pts[2, idx][None, :] + cands[:, 2:3]
            sa = _trilinear_only(anat, np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=0)).reshape(C, -1)
            pred = ((sa - anat_flat[idx][None, :]) + 100.0 * np.log(np.maximum(J_c_arr, 0.25))) / sd[e]
            diff = (y_flat[e, idx, t][None, :] / sd[e]) - pred
            if len(idx) > J_c + 2:
                Qc, _ = qr(coil_flat[idx], mode="economic", check_finite=False)
                diff = diff - (diff @ Qc) @ Qc.T
            el = np.where(okJ, np.mean(np.minimum(diff * diff, 12.0), axis=1), 1e6)
            eloss.append(el)
        if eloss:
            arr = np.stack(eloss, axis=0)
            sc = (np.sort(arr, axis=0)[0] + np.sort(arr, axis=0)[1]) if len(eloss) == 3 else np.sum(arr, axis=0)
            d_cur = cands[int(np.argmin(sc))].copy()
        else:
            d_cur = np.zeros(3)
        e_cur = np.zeros(R)
        q_diag = np.concatenate([np.full(3, 0.25), 1.0 / (b0_amp ** 2)])
        for _ in range(4):
            Hk = np.diag(q_diag + 0.05)
            rhsk = -(q_diag * np.concatenate([d_cur, e_cur]))
            psi_t = d_cur @ b0_motion.T + e_cur
            for e in range(3):
                idx = np.flatnonzero(obs_all[e, :, t])
                if len(idx) < 4:
                    continue
                pe = pe_scale[e]
                w_v = psi_t @ b0_flat[:, idx]
                dw_v = psi_t @ db0_flat[:, idx]
                J_v = np.maximum(1.0 + pe * dw_v, 0.2)
                coords = grid_pts[:, idx].copy()
                coords[0] += d_cur[0]; coords[1] += d_cur[1] + pe * w_v; coords[2] += d_cur[2]
                av, gx, gy, gz = _trilinear_val_and_grad(anat, coords)
                res = (y_flat[e, idx, t] - ((av - anat_flat[idx]) + 100.0 * np.log(J_v))) / sd[e]
                wh = 1.0 / np.maximum(1.0, np.abs(res) / 2.0)
                d_psi = (pe * b0_flat[:, idx] * gy[None, :] + 100.0 * pe * db0_flat[:, idx] / J_v[None, :]).T
                d_del = np.column_stack([gx, gy, gz]) + d_psi @ b0_motion
                Jk = np.hstack([d_del, d_psi]) / sd[e]
                Hk += (Jk * wh[:, None]).T @ Jk
                rhsk += (Jk * wh[:, None]).T @ res
            st = np.linalg.solve(Hk, rhsk)
            d_cur = np.clip(d_cur + 0.7 * st[:3], -2.0, 2.0)
            e_cur = e_cur + 0.7 * st[3:]
        delta_est[t] = d_cur
        eta_est[t] = e_cur

    def cache_frame_lin(t):
        psi_t = delta_est[t] @ b0_motion.T + eta_est[t]
        for e in range(3):
            v_idx = np.flatnonzero(obs_all[e, :, t])
            if len(v_idx) == 0:
                continue
            pe = pe_scale[e]
            w_v = psi_t @ b0_flat[:, v_idx]
            dw_v = psi_t @ db0_flat[:, v_idx]
            J_v = np.maximum(1.0 + pe * dw_v, 0.2)
            coords = grid_pts[:, v_idx].copy()
            coords[0] += delta_est[t, 0]; coords[1] += delta_est[t, 1] + pe * w_v; coords[2] += delta_est[t, 2]
            av = _trilinear_only(anat, coords)
            yt = (y_flat[e, v_idx, t] - ((av - anat_flat[v_idx]) + 100.0 * np.log(J_v))) / sd[e]
            m_s = (_trilinear_only(maps, coords) * echo_scale[e, :, None]).T / sd[e]
            X_G = (coil_flat[v_idx][:, :, None] * drift_full[:, t][None, None, :]).reshape(len(v_idx), L_drift) / sd[e]
            if t == 0:
                A = np.hstack([m_s, X_G])
            else:
                wp = timing_flat[v_idx, None]
                A = np.hstack([m_s * wp, m_s * (1.0 - wp), X_G])
            lin_groups[(e, t)] = (A, yt)

    start_s = min(CAUSAL_LAG, T - 1)
    reg_up_to = 0
    for s in range(start_s, T):
        n_t = s + 1
        for t in range(reg_up_to, n_t):
            register_frame(t)
            cache_frame_lin(t)
        reg_up_to = n_t

        n_x = n_t * K
        n_G = 3 * L_drift
        n_tot = n_x + n_G
        Q = np.eye(n_tot)
        for k, Pk in enumerate(_gp_precision_blocks(packet["amp"], packet["tau"], tr, n_t, design=packet["design"])):
            Q[k:n_x:K, k:n_x:K] = Pk

        glist = []
        for t in range(n_t):
            for e in range(3):
                if (e, t) not in lin_groups:
                    continue
                A, yt = lin_groups[(e, t)]
                if t == 0:
                    idx = np.concatenate([np.arange(K), n_x + e * L_drift + np.arange(L_drift)])
                else:
                    idx = np.concatenate([(t - 1) * K + np.arange(2 * K), n_x + e * L_drift + np.arange(L_drift)])
                glist.append((A, yt, idx))

        wts = [np.ones(len(yt)) for (_, yt, _) in glist]
        for step_i in range(6):
            H_l = Q.copy()
            rhs_l = np.zeros(n_tot)
            for (A, yt, idx), wt in zip(glist, wts):
                AW = A * wt[:, None]
                H_l[idx[:, None], idx[None, :]] += AW.T @ A
                rhs_l[idx] += AW.T @ yt
            sol = cho_solve(cho_factor(H_l, check_finite=False), rhs_l, check_finite=False)
            for gi, (A, yt, idx) in enumerate(glist):
                r = np.abs(yt - A @ sol[idx])
                if step_i < 2:
                    wts[gi] = 1.0 / np.maximum(1.0, r / 1.7)
                else:
                    rate = (np.minimum(r * r, 16.0).sum() + 10.0) / (len(r) + 10.0)
                    conf = 1.0 / (1.0 + (rate / (4.2 if step_i == 2 else 3.0)) ** 9)
                    wts[gi] = conf / (1.0 + (r / 3.65) ** 6)

        x_sol = sol[:n_x].reshape(n_t, K)
        if s < T - 1:
            x_out[s - CAUSAL_LAG] = x_sol[s - CAUSAL_LAG]
        else:
            for t_emit in range(max(0, s - CAUSAL_LAG), T):
                x_out[t_emit] = x_sol[t_emit]

    maps_B = maps[:M].reshape(M, -1)
    maps_N = maps[M:].reshape(K - M, -1)
    B = (maps_B.T @ x_out[:, :M].T).reshape(D, H, W, T)
    N = (maps_N.T @ x_out[:, M:].T).reshape(D, H, W, T)
    return np.stack([B, N], axis=0)
