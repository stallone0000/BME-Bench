"""Strictly causal (fixed-lag L=2) joint multi-physics multi-echo 4D fMRI solver."""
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

    c00 = a000 * wx0 + a100 * wx
    c01 = a001 * wx0 + a101 * wx
    c10 = a010 * wx0 + a110 * wx
    c11 = a011 * wx0 + a111 * wx
    c0 = c00 * wy0 + c10 * wy
    c1 = c01 * wy0 + c11 * wy
    val = c0 * wz0 + c1 * wz

    gx = ((a100 - a000) * wy0 * wz0 + (a101 - a001) * wy0 * wz +
          (a110 - a010) * wy * wz0 + (a111 - a011) * wy * wz) * in_x
    gy = ((a010 - a000) * wx0 * wz0 + (a011 - a001) * wx0 * wz +
          (a110 - a100) * wx * wz0 + (a111 - a101) * wx * wz) * in_y
    gz = (c1 - c0) * in_z
    return val, gx, gy, gz


def _trilinear_anat_and_maps(anat, maps, coords):
    D, H, W = anat.shape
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

    w000 = wx0 * wy0 * wz0; w001 = wx0 * wy0 * wz
    w010 = wx0 * wy * wz0;  w011 = wx0 * wy * wz
    w100 = wx * wy0 * wz0;  w101 = wx * wy0 * wz
    w110 = wx * wy * wz0;   w111 = wx * wy * wz

    a000 = anat[x0, y0, z0]; a001 = anat[x0, y0, z1]
    a010 = anat[x0, y1, z0]; a011 = anat[x0, y1, z1]
    a100 = anat[x1, y0, z0]; a101 = anat[x1, y0, z1]
    a110 = anat[x1, y1, z0]; a111 = anat[x1, y1, z1]
    a_val = (a000 * w000 + a001 * w001 + a010 * w010 + a011 * w011 +
             a100 * w100 + a101 * w101 + a110 * w110 + a111 * w111)
    a_gx = ((a100 - a000) * wy0 * wz0 + (a101 - a001) * wy0 * wz +
            (a110 - a010) * wy * wz0 + (a111 - a011) * wy * wz) * in_x
    a_gy = ((a010 - a000) * wx0 * wz0 + (a011 - a001) * wx0 * wz +
            (a110 - a100) * wx * wz0 + (a111 - a101) * wx * wz) * in_y
    a_gz = ((a001 - a000) * wx0 * wy0 + (a011 - a010) * wx0 * wy +
            (a101 - a100) * wx * wy0 + (a111 - a110) * wx * wy) * in_z

    m_val = (maps[:, x0, y0, z0] * w000 + maps[:, x0, y0, z1] * w001 +
             maps[:, x0, y1, z0] * w010 + maps[:, x0, y1, z1] * w011 +
             maps[:, x1, y0, z0] * w100 + maps[:, x1, y0, z1] * w101 +
             maps[:, x1, y1, z0] * w110 + maps[:, x1, y1, z1] * w111)
    interp = (x0, y0, z0, x1, y1, z1, wx, wy, wz, wx0, wy0, wz0, in_x, in_y, in_z)
    return a_val, a_gx, a_gy, a_gz, m_val, interp


def _grad_from_interp(vol, interp):
    x0, y0, z0, x1, y1, z1, wx, wy, wz, wx0, wy0, wz0, in_x, in_y, in_z = interp
    a000 = vol[x0, y0, z0]; a001 = vol[x0, y0, z1]
    a010 = vol[x0, y1, z0]; a011 = vol[x0, y1, z1]
    a100 = vol[x1, y0, z0]; a101 = vol[x1, y0, z1]
    a110 = vol[x1, y1, z0]; a111 = vol[x1, y1, z1]
    gx = ((a100 - a000) * wy0 * wz0 + (a101 - a001) * wy0 * wz +
          (a110 - a010) * wy * wz0 + (a111 - a011) * wy * wz) * in_x
    gy = ((a010 - a000) * wx0 * wz0 + (a011 - a001) * wx0 * wz +
          (a110 - a100) * wx * wz0 + (a111 - a101) * wx * wz) * in_y
    gz = ((a001 - a000) * wx0 * wy0 + (a011 - a010) * wx0 * wy +
          (a101 - a100) * wx * wy0 + (a111 - a110) * wx * wy) * in_z
    return gx, gy, gz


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


def _coarse_pose_search(y_frame, obs_frame, anat, b0_flat, db0_flat, b0_mot, pe_scale, sd,
                        coil_q, pred_bg_frame, grid_pts, cand_deltas, proj_coil=True):
    C = len(cand_deltas)
    anat_flat = anat.ravel()
    echo_losses = []
    for e in range(3):
        idx = np.flatnonzero(obs_frame[e])
        if len(idx) < 4:
            continue
        target = (y_frame[e, idx] - pred_bg_frame[e, idx]) / sd[e]
        pts = grid_pts[:, idx]
        a0 = anat_flat[idx]
        pe = pe_scale[e]
        psi_c = cand_deltas @ b0_mot.T
        w_c = psi_c @ b0_flat[:, idx]
        dw_c = psi_c @ db0_flat[:, idx]
        J_c = 1.0 + pe * dw_c
        valid_J = np.all(J_c > 0.25, axis=1)
        logJ = 100.0 * np.log(np.maximum(J_c, 0.25))
        cx = pts[0][None, :] + cand_deltas[:, 0:1]
        cy = pts[1][None, :] + cand_deltas[:, 1:2] + pe * w_c
        cz = pts[2][None, :] + cand_deltas[:, 2:3]
        sa = _trilinear_only(anat, np.stack([cx.ravel(), cy.ravel(), cz.ravel()], axis=0)).reshape(C, -1)
        pred = ((sa - a0[None, :]) + logJ) / sd[e]
        diff = target[None, :] - pred
        if proj_coil and coil_q[e] is not None and len(idx) > coil_q[e].shape[1] + 2:
            Q_c = coil_q[e]
            diff = diff - (diff @ Q_c) @ Q_c.T
        e_loss = np.mean(np.minimum(diff * diff, 12.0), axis=1)
        e_loss = np.where(valid_J, e_loss, 1e6)
        echo_losses.append(e_loss)

    if not echo_losses:
        return cand_deltas[0].copy(), 0.0
    arr = np.stack(echo_losses, axis=0)
    if len(echo_losses) == 3:
        arr_s = np.sort(arr, axis=0)
        scores = arr_s[0] + arr_s[1]
    elif len(echo_losses) == 2:
        scores = np.minimum(arr[0], 6.0) + np.minimum(arr[1], 6.0)
    else:
        scores = arr[0]
    best = int(np.argmin(scores))
    return cand_deltas[best].copy(), float(scores[best])


def _local_align_frame(d_init, eta_init, y_frame, obs_frame, anat, b0_flat, db0_flat, b0_mot,
                       b0_amp, pe_scale, sd, pred_bg_frame, grid_pts, n_iter=3):
    anat_flat = anat.ravel()
    d_cur = d_init.copy()
    e_cur = eta_init.copy()
    q_diag = np.concatenate([np.full(3, 0.25), 1.0 / (b0_amp ** 2)])

    for _ in range(n_iter):
        H_k = np.diag(q_diag + 0.05)
        rhs_k = -(q_diag * np.concatenate([d_cur, e_cur]))
        psi_t = d_cur @ b0_mot.T + e_cur
        echo_data = []
        for e in range(3):
            idx = np.flatnonzero(obs_frame[e])
            if len(idx) < 4:
                continue
            pe = pe_scale[e]
            inv_sd = 1.0 / sd[e]
            w_v = psi_t @ b0_flat[:, idx]
            dw_v = psi_t @ db0_flat[:, idx]
            J_v = np.maximum(1.0 + pe * dw_v, 0.2)
            logJ = 100.0 * np.log(J_v)
            coords = grid_pts[:, idx].copy()
            coords[0] += d_cur[0]
            coords[1] += d_cur[1] + pe * w_v
            coords[2] += d_cur[2]
            av, gx, gy, gz = _trilinear_val_and_grad(anat, coords)
            pred = (av - anat_flat[idx]) + logJ + pred_bg_frame[e, idx]
            res = (y_frame[e, idx] - pred) * inv_sd
            rate = float(np.mean(np.minimum(res * res, 16.0)))
            d_psi = (pe * b0_flat[:, idx] * gy[None, :] + 100.0 * pe * db0_flat[:, idx] / J_v[None, :]).T
            d_del = np.column_stack([gx, gy, gz]) + d_psi @ b0_mot
            Jk = np.hstack([d_del, d_psi]) * inv_sd
            echo_data.append((rate, res, Jk))

        if not echo_data:
            break
        med_r = float(np.median([ed[0] for ed in echo_data]))
        for rate, res, Jk in echo_data:
            w_e = 1.0 / (1.0 + (rate / max(3.5, 2.2 * med_r)) ** 4)
            w_v = w_e / np.maximum(1.0, np.abs(res) / 1.8)
            Jw = Jk * w_v[:, None]
            H_k += Jw.T @ Jk
            rhs_k += Jw.T @ res

        try:
            st = np.linalg.solve(H_k, rhs_k)
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        for _ls in range(5):
            dn = np.clip(d_cur + alpha * st[:3], -2.0, 2.0)
            en = e_cur + alpha * st[3:]
            pn = dn @ b0_mot.T + en
            dw = pn @ db0_flat
            if 1.0 + min(float(np.min(pe_scale[e] * dw)) for e in range(3)) >= 0.25:
                break
            alpha *= 0.5
        d_cur, e_cur = dn, en
    return d_cur, e_cur


def recover(y, packet):
    """Strictly causal fixed-lag (L=2) joint recovery of reference-space (B, N)."""
    maps = packet["maps"]
    anat = packet["anat"]
    b0_basis = packet["b0_basis"]
    b0_motion = packet["b0_motion"]
    pe_scale = packet["pe_scale"]
    coil = packet["coil"]
    drift_full = packet["drift"]
    nav_drift_full = packet["nav_drift"]
    delta_nav_full = packet["delta"]
    nav_sd = packet["nav_sd"]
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
    U = nav_drift_full.shape[0]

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
    maps_B_flat = maps[:M].reshape(M, V)
    maps_N_flat = maps[M:].reshape(K - M, V)

    g1 = np.linspace(-1.5, 1.5, 4)
    cand_grid = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), axis=-1).reshape(-1, 3)

    y_flat_all = y.reshape(3, V, T)
    obs_all = np.isfinite(y_flat_all)

    # Strictly causal lazy indexing (frames > s are never accessed!)
    obs_groups = {}
    coil_qr_by_t = {}
    lin_cache = {}
    block_cache = {}

    x_out = np.zeros((T, K), dtype=np.float64)
    x_cur = np.zeros((0, K), dtype=np.float64)
    G_cur = np.zeros((3, L_drift), dtype=np.float64)
    delta_cur = np.zeros((0, 3), dtype=np.float64)
    eta_cur = np.zeros((0, R), dtype=np.float64)
    B_cur = np.zeros((U, 3), dtype=np.float64)
    ro_rel = {}
    nav_wt = []
    spike_wts = {}

    def index_frame(t):
        c_list = [None, None, None]
        for e in range(3):
            v_idx = np.flatnonzero(obs_all[e, :, t])
            if len(v_idx) > 0:
                obs_groups[(e, t)] = (v_idx, y_flat_all[e, v_idx, t])
                spike_wts[(e, t)] = np.ones(len(v_idx), dtype=np.float64)
                ro_rel[(e, t)] = 1.0
                if len(v_idx) > J_c + 2:
                    c_list[e], _ = qr(coil_flat[v_idx], mode="economic", check_finite=False)
        coil_qr_by_t[t] = c_list
        nav_wt.append(1.0)

    def get_lin(e, t, d_t, psi_t, drift_t):
        key = (e, t)
        cached = lin_cache.get(key)
        if cached is not None:
            if np.max(np.abs(d_t - cached[0])) < 0.008 and np.max(np.abs(psi_t - cached[1])) < 0.012:
                return cached
        v_idx, _ = obs_groups[key]
        pe = pe_scale[e]
        w_v = psi_t @ b0_flat[:, v_idx]
        dw_v = psi_t @ db0_flat[:, v_idx]
        J_v = np.maximum(1.0 + pe * dw_v, 0.15)
        coords = grid_pts[:, v_idx].copy()
        coords[0] += d_t[0]
        coords[1] += d_t[1] + pe * w_v
        coords[2] += d_t[2]
        a_val, a_gx, a_gy, a_gz, m_val, interp_t = _trilinear_anat_and_maps(anat, maps, coords)
        m_val_s = (m_val * echo_scale[e, :, None]).T
        X_G = (coil_flat[v_idx][:, :, None] * drift_t[None, None, :]).reshape(len(v_idx), L_drift)
        entry = (d_t.copy(), psi_t.copy(), a_val, a_gx, a_gy, a_gz, m_val_s, interp_t, X_G, J_v)
        lin_cache[key] = entry
        return entry

    start_s = min(CAUSAL_LAG, T - 1)
    for s in range(start_s, T):
        n_t = s + 1
        n_prev = x_cur.shape[0]
        for t in range(n_prev, n_t):
            index_frame(t)

        drift = drift_full[:, :n_t]
        nav_drift = nav_drift_full[:, :n_t]
        delta_nav = delta_nav_full[:n_t]

        x_new_arr = np.zeros((n_t, K), dtype=np.float64)
        delta_new_arr = np.zeros((n_t, 3), dtype=np.float64)
        eta_new_arr = np.zeros((n_t, R), dtype=np.float64)
        if n_prev > 0:
            x_new_arr[:n_prev] = x_cur
            x_new_arr[n_prev:] = x_cur[-1] * 0.7
            delta_new_arr[:n_prev] = delta_cur
            eta_new_arr[:n_prev] = eta_cur
            eta_new_arr[n_prev:] = eta_cur[-1] * 0.7

        if n_prev == 0:
            zero_bg = np.zeros((3, V), dtype=np.float64)
            for t in range(n_t):
                if np.any(obs_all[:, :, t]):
                    cands_t = np.vstack([cand_grid, np.zeros((1, 3)), np.clip(delta_nav[t:t + 1], -1.9, 1.9)])
                    d0, _ = _coarse_pose_search(
                        y_flat_all[:, :, t], obs_all[:, :, t], anat, b0_flat, db0_flat, b0_motion, pe_scale, sd,
                        coil_qr_by_t[t], zero_bg, grid_pts, cands_t, proj_coil=True
                    )
                    delta_new_arr[t] = d0
                else:
                    delta_new_arr[t] = np.clip(delta_nav[t], -1.8, 1.8)
            if U >= 1 and np.all(np.abs(nav_drift[0]) > 1e-6):
                B_cur[0] = np.clip(np.median((delta_nav - delta_new_arr) / nav_drift[0, :, None], axis=0), -2.5, 2.5)
        else:
            for t in range(n_prev, n_t):
                pred_bg = np.zeros((3, V), dtype=np.float64)
                b_prev = x_cur[-1, :M] @ maps_B_flat
                n_prev_f = x_cur[-1, M:] @ maps_N_flat
                for e in range(3):
                    pred_bg[e] = coil_flat @ (G_cur[e].reshape(J_c, P_c) @ drift[:, t]) + 0.65 * (n_prev_f + (te[e] / 30.0) * b_prev)
                d_prev = delta_new_arr[t - 1]
                d_nav_cal = np.clip(delta_nav[t] - nav_drift[:, t] @ B_cur, -1.95, 1.95)
                if np.any(obs_all[:, :, t]):
                    c2 = np.vstack([d_prev[None, :], d_nav_cal[None, :]])
                    d_best, l_best = _coarse_pose_search(
                        y_flat_all[:, :, t], obs_all[:, :, t], anat, b0_flat, db0_flat, b0_motion, pe_scale, sd,
                        coil_qr_by_t[t], pred_bg, grid_pts, c2, proj_coil=False
                    )
                    if l_best > 9.5:
                        d_grid, l_grid = _coarse_pose_search(
                            y_flat_all[:, :, t], obs_all[:, :, t], anat, b0_flat, db0_flat, b0_motion, pe_scale, sd,
                            coil_qr_by_t[t], pred_bg, grid_pts, cand_grid, proj_coil=False
                        )
                        if l_grid < l_best:
                            d_best = d_grid
                    n_loc_it = 2 if l_best < 6.5 else 3
                    d_ref, e_ref = _local_align_frame(
                        d_best, eta_new_arr[t], y_flat_all[:, :, t], obs_all[:, :, t],
                        anat, b0_flat, db0_flat, b0_motion, b0_amp, pe_scale, sd, pred_bg, grid_pts, n_iter=n_loc_it
                    )
                    delta_new_arr[t] = d_ref
                    eta_new_arr[t] = e_ref
                else:
                    jump = np.linalg.norm(d_nav_cal - d_prev)
                    delta_new_arr[t] = d_nav_cal if jump < 1.6 else d_prev

        x_cur, delta_cur, eta_cur = x_new_arr, delta_new_arr, eta_new_arr

        n_x = n_t * K
        n_G = 3 * L_drift
        n_d = 3 * n_t
        n_eta = R * n_t
        n_B = 3 * U
        off_G = n_x
        off_d = off_G + n_G
        off_e = off_d + n_d
        off_b = off_e + n_eta
        n_tot = off_b + n_B

        Q_base = np.zeros((n_tot, n_tot), dtype=np.float64)
        for k, Pk in enumerate(_gp_precision_blocks(packet["amp"], packet["tau"], tr, n_t, design=packet["design"])):
            Q_base[k:n_x:K, k:n_x:K] = Pk
        Q_base[off_G:off_G + n_G, off_G:off_G + n_G] = np.eye(n_G)
        Q_base[off_d:off_d + n_d, off_d:off_d + n_d] = (1.0 / 2.25) * np.eye(n_d)
        for r_i, Pr in enumerate(_gp_precision_blocks(b0_amp, packet["b0_tau"], tr, n_t, design=None)):
            Q_base[off_e + r_i:off_e + n_eta:R, off_e + r_i:off_e + n_eta:R] = Pr
        Q_base[off_b:off_b + n_B, off_b:off_b + n_B] = np.eye(n_B)

        sig_step = 0.30
        step_wt = np.ones(max(0, n_t - 1), dtype=np.float64)
        for t in range(1, n_t):
            d_step = np.linalg.norm(delta_cur[t] - delta_cur[t - 1]) / sig_step
            step_wt[t - 1] = 1.0 / (1.0 + (d_step / 2.2) ** 4)

        is_cold = (n_prev == 0)
        n_outer = 6 if is_cold else 3
        refresh_all = is_cold or (s == 6)
        active_start = 0 if refresh_all else max(0, n_t - 3)

        H_frozen = Q_base.copy()
        rhs_frozen_const = np.zeros(n_tot, dtype=np.float64)
        frozen_set = set()
        if active_start > 0:
            for t in range(active_start):
                for e in range(3):
                    bc = block_cache.get((e, t))
                    if bc is not None:
                        theta0_loc, HtH, Htr0 = bc
                        idx_loc = np.concatenate([
                            np.arange(K) if t == 0 else ((t - 1) * K + np.arange(2 * K)),
                            off_G + e * L_drift + np.arange(L_drift),
                            off_d + t * 3 + np.arange(3),
                            off_e + t * R + np.arange(R),
                        ])
                        H_frozen[idx_loc[:, None], idx_loc[None, :]] += HtH
                        rhs_frozen_const[idx_loc] += Htr0 + HtH @ theta0_loc
                        frozen_set.add((e, t))

        inv_nav_sd2 = 1.0 / (nav_sd * nav_sd)

        for it in range(n_outer):
            psi_cur = delta_cur @ b0_motion.T + eta_cur
            theta_cur = np.concatenate([
                x_cur.ravel(), G_cur.ravel(), delta_cur.ravel(), eta_cur.ravel(), B_cur.ravel()
            ])
            H_mat = H_frozen.copy()
            rhs = rhs_frozen_const - H_frozen @ theta_cur

            B_vols = {}
            N_vols = {}
            for t in range(max(0, active_start - 1), n_t):
                B_vols[t] = (x_cur[t, :M] @ maps_B_flat).reshape(D, H, W)
                N_vols[t] = (x_cur[t, M:] @ maps_N_flat).reshape(D, H, W)

            # 1. Motion temporal smoothness
            for t in range(1, n_t):
                w_s = step_wt[t - 1] / (sig_step ** 2)
                diff = delta_cur[t] - delta_cur[t - 1]
                i0 = off_d + (t - 1) * 3
                i1 = off_d + t * 3
                for c in range(3):
                    H_mat[i0 + c, i0 + c] += w_s
                    H_mat[i1 + c, i1 + c] += w_s
                    H_mat[i0 + c, i1 + c] -= w_s
                    H_mat[i1 + c, i0 + c] -= w_s
                    rhs[i0 + c] += w_s * diff[c]
                    rhs[i1 + c] -= w_s * diff[c]

            # 2. Navigator observations (fast direct accumulation without np.outer)
            for t in range(n_t):
                nd_t = nav_drift[:, t]
                pred_nav = delta_cur[t] + nd_t @ B_cur
                err_nav = delta_nav[t] - pred_nav
                w_n = nav_wt[t]
                id_t = off_d + t * 3
                for c in range(3):
                    w_c = w_n * inv_nav_sd2[c]
                    e_c = err_nav[c]
                    H_mat[id_t + c, id_t + c] += w_c
                    rhs[id_t + c] += w_c * e_c
                    for u in range(U):
                        iu = off_b + u * 3 + c
                        v_u = nd_t[u]
                        H_mat[id_t + c, iu] += w_c * v_u
                        H_mat[iu, id_t + c] += w_c * v_u
                        rhs[iu] += w_c * v_u * e_c
                        for u2 in range(U):
                            H_mat[iu, off_b + u2 * 3 + c] += w_c * v_u * nd_t[u2]

            # 3. Active multi-echo observations
            for t in range(n_t):
                t_prev = max(t - 1, 0)
                psi_t = psi_cur[t]
                d_t = delta_cur[t]
                x_t = x_cur[t]
                x_p = x_cur[t_prev]
                for e in range(3):
                    if (e, t) in frozen_set:
                        continue
                    grp = obs_groups.get((e, t))
                    if grp is None:
                        continue
                    v_idx, y_obs_g = grp
                    pe = pe_scale[e]
                    inv_sd = 1.0 / sd[e]
                    _, _, a_val, a_gx, a_gy, a_gz, m_val_s, interp_t, X_G, J_v = get_lin(
                        e, t, d_t, psi_t, drift[:, t]
                    )

                    if t not in B_vols:
                        B_vols[t] = (x_t[:M] @ maps_B_flat).reshape(D, H, W)
                        N_vols[t] = (x_t[M:] @ maps_N_flat).reshape(D, H, W)
                    if t_prev not in B_vols:
                        B_vols[t_prev] = (x_p[:M] @ maps_B_flat).reshape(D, H, W)
                        N_vols[t_prev] = (x_p[M:] @ maps_N_flat).reshape(D, H, W)

                    F_t_vol = N_vols[t] + (te[e] / 30.0) * B_vols[t]
                    fc_gx, fc_gy, fc_gz = _grad_from_interp(F_t_vol, interp_t)
                    if t == 0:
                        f_val = m_val_s @ x_t
                        tot_gx, tot_gy, tot_gz = a_gx + fc_gx, a_gy + fc_gy, a_gz + fc_gz
                    else:
                        wt_p = timing_flat[v_idx]
                        wt_c = 1.0 - wt_p
                        f_val = wt_c * (m_val_s @ x_t) + wt_p * (m_val_s @ x_p)
                        F_p_vol = N_vols[t_prev] + (te[e] / 30.0) * B_vols[t_prev]
                        fp_gx, fp_gy, fp_gz = _grad_from_interp(F_p_vol, interp_t)
                        tot_gx = a_gx + wt_c * fc_gx + wt_p * fp_gx
                        tot_gy = a_gy + wt_c * fc_gy + wt_p * fp_gy
                        tot_gz = a_gz + wt_c * fc_gz + wt_p * fp_gz

                    drift_val = X_G @ G_cur[e]
                    pred_y = (a_val - anat_flat[v_idx]) + 100.0 * np.log(J_v) + f_val + drift_val
                    res_g = (y_obs_g - pred_y) * inv_sd

                    dC_dpsi = (pe * b0_flat[:, v_idx] * tot_gy[None, :] + 100.0 * pe * db0_flat[:, v_idx] / J_v[None, :]).T
                    dC_ddelta = np.column_stack([tot_gx, tot_gy, tot_gz]) + dC_dpsi @ b0_motion
                    if t == 0:
                        J_loc = np.hstack([m_val_s, X_G, dC_ddelta, dC_dpsi]) * inv_sd
                        idx_loc = np.concatenate([
                            np.arange(K),
                            off_G + e * L_drift + np.arange(L_drift),
                            off_d + np.arange(3),
                            off_e + np.arange(R),
                        ])
                    else:
                        wp = timing_flat[v_idx, None]
                        J_loc = np.hstack([m_val_s * wp, m_val_s * (1.0 - wp), X_G, dC_ddelta, dC_dpsi]) * inv_sd
                        idx_loc = np.concatenate([
                            (t - 1) * K + np.arange(2 * K),
                            off_G + e * L_drift + np.arange(L_drift),
                            off_d + t * 3 + np.arange(3),
                            off_e + t * R + np.arange(R),
                        ])

                    w_vox = ro_rel[(e, t)] * spike_wts[(e, t)]
                    JW = J_loc * w_vox[:, None]
                    HtH = JW.T @ J_loc
                    Htr0 = JW.T @ res_g
                    H_mat[idx_loc[:, None], idx_loc[None, :]] += HtH
                    rhs[idx_loc] += Htr0
                    block_cache[(e, t)] = (theta_cur[idx_loc].copy(), HtH, Htr0)

            lm_damp = 0.08 if (is_cold and it < 2) else 0.015
            H_mat[off_d:off_b, off_d:off_b] += lm_damp * np.eye(n_d + n_eta)

            try:
                step = cho_solve(cho_factor(H_mat, check_finite=False), rhs, check_finite=False)
            except np.linalg.LinAlgError:
                H_mat += 1e-2 * np.eye(n_tot)
                step = cho_solve(cho_factor(H_mat, check_finite=False), rhs, check_finite=False)

            alpha = 1.0
            for _ls in range(8):
                x_cand = x_cur + alpha * step[:n_x].reshape(n_t, K)
                G_cand = G_cur + alpha * step[off_G:off_d].reshape(3, L_drift)
                d_cand = np.clip(delta_cur + alpha * step[off_d:off_e].reshape(n_t, 3), -2.0, 2.0)
                e_cand = eta_cur + alpha * step[off_e:off_b].reshape(n_t, R)
                B_cand = B_cur + alpha * step[off_b:].reshape(U, 3)
                psi_cand = d_cand @ b0_motion.T + e_cand
                dw_all = psi_cand @ db0_flat
                min_J = 1.0 + min(float(np.min(pe_scale[e] * dw_all)) for e in range(3))
                if min_J >= 0.22:
                    break
                alpha *= 0.5

            max_d_move = float(np.max(np.abs(d_cand - delta_cur)))
            x_cur, G_cur, delta_cur, eta_cur, B_cur = x_cand, G_cand, d_cand, e_cand, B_cand

            psi_cur = delta_cur @ b0_motion.T + eta_cur
            for t in range(1, n_t):
                d_step = np.linalg.norm(delta_cur[t] - delta_cur[t - 1]) / sig_step
                step_wt[t - 1] = 1.0 / (1.0 + (d_step / 2.2) ** 4)
            for t in range(n_t):
                pred_nav = delta_cur[t] + nav_drift[:, t] @ B_cur
                r_n = np.max(np.abs((delta_nav[t] - pred_nav) / nav_sd))
                if is_cold and it < 2:
                    nav_wt[t] = 1.0 / max(1.0, r_n / 2.2)
                else:
                    nav_wt[t] = 1.0 / (1.0 + (r_n / 3.4) ** 6)

            max_new_rate = 0.0
            for t in range(active_start, n_t):
                t_prev = max(t - 1, 0)
                psi_t = psi_cur[t]
                d_t = delta_cur[t]
                x_t = x_cur[t]
                x_p = x_cur[t_prev]
                is_new_frame = (t >= n_prev)
                warmup = (is_cold and it < 2) or (is_new_frame and it == 0)

                for e in range(3):
                    grp = obs_groups.get((e, t))
                    if grp is None:
                        continue
                    v_idx, y_obs_g = grp
                    inv_sd = 1.0 / sd[e]
                    _, _, a_val, _, _, _, m_val_s, _, X_G, J_v = get_lin(e, t, d_t, psi_t, drift[:, t])
                    if t == 0:
                        f_val = m_val_s @ x_t
                    else:
                        wt_p = timing_flat[v_idx]
                        f_val = (1.0 - wt_p) * (m_val_s @ x_t) + wt_p * (m_val_s @ x_p)
                    drift_val = X_G @ G_cur[e]
                    r_abs = np.abs((y_obs_g - ((a_val - anat_flat[v_idx]) + 100.0 * np.log(J_v) + f_val + drift_val)) * inv_sd)

                    if warmup:
                        spike_wts[(e, t)] = 1.0 / np.maximum(1.0, r_abs / 1.8)
                        ro_rel[(e, t)] = 1.0
                    else:
                        n_v = len(v_idx)
                        bad = float(np.sum(np.minimum(r_abs ** 2, 16.0)))
                        rate = (bad + 10.0) / (n_v + 10.0)
                        if is_new_frame and rate > max_new_rate:
                            max_new_rate = rate
                        thresh = 3.8 if (is_cold and it == 2) or (is_new_frame and it == 1) else 2.85
                        ro_rel[(e, t)] = 1.0 / (1.0 + (rate / thresh) ** 8)
                        spike_wts[(e, t)] = 1.0 / (1.0 + (r_abs / 3.5) ** 6)
                    block_cache.pop((e, t), None)

            if (not is_cold) and (not refresh_all) and it == 1 and max_new_rate < 2.4 and max_d_move < 0.03:
                break

        if s < T - 1:
            x_out[s - CAUSAL_LAG] = x_cur[s - CAUSAL_LAG]
        else:
            for t_emit in range(max(0, s - CAUSAL_LAG), T):
                x_out[t_emit] = x_cur[t_emit]

    maps_B = maps[:M].reshape(M, -1)
    maps_N = maps[M:].reshape(K - M, -1)
    B = (maps_B.T @ x_out[:, :M].T).reshape(D, H, W, T)
    N = (maps_N.T @ x_out[:, M:].T).reshape(D, H, W, T)
    return np.stack([B, N], axis=0)
