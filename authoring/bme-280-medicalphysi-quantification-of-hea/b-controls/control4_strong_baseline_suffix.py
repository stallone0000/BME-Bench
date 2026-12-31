"""Control 4: Strong competent baseline.
Bug-free, full classical solver:
- Robust IRLS/trimmed bone translation estimation (handles correlated outliers accurately)
- Per-ray shell-aware Huber Gauss-Newton profile fitting (models tissue + yielding thermoplastic shell + blur + plastic + thickness + local gain/dc)
- Exact inverse ray-polygon intersection (accounts for non-circular contour curvature under setup translation)
- Iterative spatio-temporal Gaussian inpainting + edge-preserving denoising for missing sectors & streaks
Omits joint absolute-radius concentric ring artifact separation.
"""
from scipy.special import erfc as _erfc_sb
from scipy.ndimage import gaussian_filter as _gf_sb


def _sb_robust_bone(bone_t):
    c = np.median(bone_t, axis=0)
    for _ in range(5):
        d = np.linalg.norm(bone_t - c[None, :], axis=1)
        med = float(np.median(d))
        thr = max(0.8, 2.5 * max(med, 0.2))
        w = np.where(d < thr, 1.0 / (1.0 + (d / max(thr, 0.5)) ** 2), 0.0)
        if np.sum(w) > 0:
            c = np.sum(w[:, None] * bone_t, axis=0) / np.sum(w)
    d = np.linalg.norm(bone_t - c[None, :], axis=1)
    inl = d < 1.0
    if int(np.sum(inl)) >= 8:
        c = np.mean(bone_t[inl], axis=0)
    return c


def _sb_translate_intersect(Y, dx, dy):
    Z, A = Y.shape
    theta = 2.0 * np.pi * np.arange(A) / A
    ct, st = np.cos(theta), np.sin(theta)
    out = np.empty_like(Y, dtype=np.float64)
    for i in range(Z):
        qx = Y[i] * ct + dx
        qy = Y[i] * st + dy
        phi = np.mod(np.arctan2(qy, qx), 2.0 * np.pi)
        m0 = int(np.argmin(phi))
        phi_r = np.roll(phi, -m0)
        qx_r = np.roll(qx, -m0)
        qy_r = np.roll(qy, -m0)
        if not np.all(np.diff(phi_r) > 0):
            out[i] = Y[i] + dx * ct + dy * st
            continue
        phi_ext = np.concatenate(([phi_r[-1] - 2.0 * np.pi], phi_r, [phi_r[0] + 2.0 * np.pi]))
        qx_ext = np.concatenate(([qx_r[-1]], qx_r, [qx_r[0]]))
        qy_ext = np.concatenate(([qy_r[-1]], qy_r, [qy_r[0]]))
        idx = np.searchsorted(phi_ext, theta, side="right") - 1
        ax, ay = qx_ext[idx], qy_ext[idx]
        ex, ey = qx_ext[idx + 1] - ax, qy_ext[idx + 1] - ay
        out[i] = (ax * ey - ay * ex) / (ct * ey - st * ex)
    return out


def recover(case):
    plan = case["plan"]
    mask = case["mask"]
    plastic = case["plastic"]
    thickness = float(case["thickness"])
    offset = case["offset"]
    hu = case["hu"]
    sigma = case["sigma"]
    bone = case["bone"]
    T, Z, A, K = hu.shape
    m_off = mask - plan

    r_plan_raw = np.zeros((T, Z, A), dtype=np.float64)
    obs_all = np.zeros((T, Z, A), dtype=bool)
    u_grid = np.linspace(-14.0, 10.0, 49)

    for t in range(T):
        dx, dy = _sb_robust_bone(bone[t])
        hu_t = hu[t]
        obs = np.all(np.isfinite(hu_t), axis=-1)
        sig_t = float(sigma[t])
        inv_s2 = 1.0 / (np.sqrt(2.0) * sig_t)
        y_all = (hu_t + 1000.0) / 1000.0

        zi, aj = np.where(obs)
        N = len(zi)
        y_obs = y_all[zi, aj]
        m_obs = m_off[zi, aj]
        pl_obs = plastic[zi, aj]

        T_grid = 0.5 * _erfc_sb((offset[None, :] - u_grid[:, None]) * inv_s2)
        best_cost = np.full(N, np.inf)
        best_u = np.zeros(N)
        for g_idx, u_val in enumerate(u_grid):
            sh_in = np.maximum(m_obs, u_val)
            sh_out = sh_in + thickness
            S_g = pl_obs[:, None] * 0.5 * (
                _erfc_sb((sh_in[:, None] - offset[None, :]) * inv_s2)
                - _erfc_sb((sh_out[:, None] - offset[None, :]) * inv_s2)
            )
            res = y_obs - (T_grid[g_idx][None, :] + S_g)
            ares = np.abs(res)
            loss = np.sum(np.where(ares <= 0.25, 0.5 * res * res, 0.25 * (ares - 0.125)), axis=1)
            b = loss < best_cost
            best_cost[b] = loss[b]
            best_u[b] = u_val

        u = best_u.copy()
        sh_d = np.zeros(N)
        g_v = np.ones(N)
        dc_v = np.zeros(N)
        for _ in range(6):
            sh_in = np.maximum(m_obs + sh_d, u)
            sh_out = sh_in + thickness
            T_p = 0.5 * _erfc_sb((offset[None, :] - u[:, None]) * inv_s2)
            S_base = 0.5 * (
                _erfc_sb((sh_in[:, None] - offset[None, :]) * inv_s2)
                - _erfc_sb((sh_out[:, None] - offset[None, :]) * inv_s2)
            )
            prof = T_p + pl_obs[:, None] * S_base
            pred = g_v[:, None] * prof + dc_v[:, None]
            res = y_obs - pred
            w = 1.0 / np.maximum(1.0, np.abs(res) / 0.20)

            dT_du = np.exp(-0.5 * ((offset[None, :] - u[:, None]) / sig_t) ** 2) / (np.sqrt(2.0 * np.pi) * sig_t)
            dS_dsh = pl_obs[:, None] * (
                -np.exp(-0.5 * ((offset[None, :] - sh_in[:, None]) / sig_t) ** 2)
                + np.exp(-0.5 * ((offset[None, :] - sh_out[:, None]) / sig_t) ** 2)
            ) / (np.sqrt(2.0 * np.pi) * sig_t)
            coupled = (u >= m_obs + sh_d - 0.02)[:, None]

            J = np.stack([
                g_v[:, None] * (dT_du + np.where(coupled, dS_dsh, 0.0)),
                g_v[:, None] * np.where(coupled, 0.0, dS_dsh),
                prof,
                np.ones_like(prof),
            ], axis=-1)
            wJ = w[:, :, None] * J
            H = np.einsum("nki,nkj->nij", wJ, J)
            rhs = np.einsum("nki,nk->ni", wJ, res)
            H[:, 0, 0] += 0.01
            H[:, 1, 1] += 0.4; rhs[:, 1] -= 0.4 * sh_d
            H[:, 2, 2] += 2.0; rhs[:, 2] -= 2.0 * (g_v - 1.0)
            H[:, 3, 3] += 2.0; rhs[:, 3] -= 2.0 * dc_v
            step = np.linalg.solve(H, rhs[:, :, None])[:, :, 0]
            u = np.clip(u + np.clip(step[:, 0], -0.8, 0.8), -14.5, 11.5)
            sh_d = np.clip(sh_d + np.clip(step[:, 1], -0.4, 0.4), -1.5, 1.5)
            g_v = np.clip(g_v + np.clip(step[:, 2], -0.06, 0.06), 0.82, 1.18)
            dc_v = np.clip(dc_v + np.clip(step[:, 3], -0.06, 0.06), -0.15, 0.15)

        u_map = np.zeros((Z, A), dtype=np.float64)
        u_map[zi, aj] = u
        val = np.where(obs, u_map, 0.0)
        w_m = obs.astype(np.float64)
        for _ in range(20):
            nm = _gf_sb(val * w_m, sigma=(1.2, 1.8), mode=("nearest", "wrap"))
            dn = _gf_sb(w_m, sigma=(1.2, 1.8), mode=("nearest", "wrap"))
            fl = np.where(dn > 1e-8, nm / np.maximum(dn, 1e-8), val)
            val = np.where(obs, u_map, fl)
            w_m = np.where(obs, 1.0, np.minimum(1.0, dn * 2.0))
        u_sm = _gf_sb(val, sigma=(0.45, 0.65), mode=("nearest", "wrap"))
        r_scan_full = np.clip(plan + u_sm, 22.0, 118.0)
        r_inv = _sb_translate_intersect(r_scan_full, -dx, -dy)
        r_fwd = _sb_translate_intersect(r_inv, dx, dy)
        r_plan_raw[t] = r_inv + (r_scan_full - r_fwd)
        obs_all[t] = obs

    delta_raw = r_plan_raw - plan[None, :, :]
    cur = np.where(obs_all, delta_raw, 0.0)
    w_st = obs_all.astype(np.float64)
    for _ in range(20):
        nm = _gf_sb(cur * w_st, sigma=(0.8, 1.2, 1.6), mode=("nearest", "nearest", "wrap"))
        dn = _gf_sb(w_st, sigma=(0.8, 1.2, 1.6), mode=("nearest", "nearest", "wrap"))
        fl = np.where(dn > 1e-8, nm / np.maximum(dn, 1e-8), cur)
        cur = np.where(obs_all, delta_raw, fl)
        w_st = np.where(obs_all, 1.0, np.minimum(1.0, dn * 2.0))
    sm1 = _gf_sb(cur, sigma=(0.35, 0.60, 0.75), mode=("nearest", "nearest", "wrap"))
    diff1 = cur - sm1
    out = sm1 + np.sign(diff1) * np.maximum(0.0, np.abs(diff1) - 0.15) * obs_all
    return np.clip(plan[None, :, :] + out, 20.0, 120.0)
