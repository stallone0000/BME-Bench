"""Control 4 (strong-competent-baseline): coupled RGB-D LM tracker with global gain/black
and per-frame constant disparity offset (no spatial disparity field curvature modeling).
"""
import numpy as np
from scipy.ndimage import map_coordinates, median_filter, distance_transform_edt, gaussian_filter


def _skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]], dtype=np.float64)


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-10:
        return np.eye(3) + _skew(w)
    K = _skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _project_se3(T):
    out = np.eye(4, dtype=np.float64)
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[:3, 3] = np.clip(T[:3, 3], -9.99, 9.99)
    return out


def _clean_depth_single(z):
    valid = (z >= 15.0) & (z <= 70.0)
    if not np.any(valid):
        return np.full_like(z, 38.0), np.zeros_like(valid)
    zf = z.copy()
    if not np.all(valid):
        _, idx = distance_transform_edt(~valid, return_indices=True)
        zf = zf[idx[0], idx[1]]
    med = median_filter(zf, size=3)
    inlier = valid & (np.abs(z - med) < 1.2)
    z_clean = np.where(inlier, z, med)
    return gaussian_filter(z_clean, sigma=0.6), inlier


def _estimate_affine_radiometry(c0, ct, mask):
    """Robust Huber IRLS for ct ≈ g * c0 + b on non-saturated inliers."""
    if mask.sum() < 40:
        return 1.0, 0.0
    x = c0[mask].ravel()
    y = ct[mask].ravel()
    g, b = 1.0, 0.0
    for _ in range(6):
        r = y - (g * x + b)
        # Asymmetric weight downweighting positive specular glints strongly
        w = np.where(r > 0.03, 0.02 / np.maximum(r, 0.03), 1.0 / np.maximum(np.abs(r), 0.015))
        sw = np.sum(w)
        if sw < 1e-8:
            break
        sx = np.sum(w * x)
        sy = np.sum(w * y)
        sxx = np.sum(w * x * x)
        sxy = np.sum(w * x * y)
        det = sxx * sw - sx * sx
        if abs(det) < 1e-8:
            break
        g = np.clip((sxy * sw - sx * sy) / det, 0.55, 1.55)
        b = np.clip((sxx * sy - sx * sxy) / det, -0.12, 0.12)
    return float(g), float(b)


def track(cloud, normals, scale2, K, prior):
    N, H, W, _ = cloud.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64),
                         np.arange(H, dtype=np.float64), indexing="xy")

    z0_raw = cloud[0, :, :, 2].astype(np.float64)
    z0_clean, inl0 = _clean_depth_single(z0_raw)
    rgb0 = cloud[0, :, :, 3:6].astype(np.float64)
    # Detect obvious clipped speculars in frame 0
    glint0 = (np.max(rgb0, axis=-1) > 0.90) | (np.min(rgb0, axis=-1) > 0.72)

    P0 = np.stack([(xs - cx) / fx * z0_clean, (ys - cy) / fy * z0_clean, z0_clean], axis=-1)
    # Compute smooth normals on z0_clean
    dPy = np.zeros_like(P0)
    dPx = np.zeros_like(P0)
    dPy[1:-1, :] = P0[2:, :] - P0[:-2, :]
    dPx[:, 1:-1] = P0[:, 2:] - P0[:, :-2]
    N0 = np.cross(dPy, dPx)
    n_norm = np.linalg.norm(N0, axis=-1, keepdims=True)
    N0 = N0 / np.maximum(n_norm, 1e-12)

    interior = np.zeros((H, W), dtype=bool)
    interior[2:H - 2, 2:W - 2] = True
    valid_geo0 = interior & inl0 & (n_norm[..., 0] > 1e-6)
    valid_col0 = interior & (~glint0)

    # Precompute image gradients for frames 1..6
    poses = np.zeros((N, 4, 4), dtype=np.float64)
    poses[0] = np.eye(4, dtype=np.float64)
    gains = np.ones(N, dtype=np.float64)
    blacks = np.zeros(N, dtype=np.float64)
    disp_c0 = np.zeros(N, dtype=np.float64)

    for t in range(1, N):
        T = _project_se3(prior[t])
        zt_raw = cloud[t, :, :, 2].astype(np.float64)
        _, inlt = _clean_depth_single(zt_raw)
        rgbt = cloud[t, :, :, 3:6].astype(np.float64)
        glintt = (np.max(rgbt, axis=-1) > 0.90) | (np.min(rgbt, axis=-1) > 0.72)

        # Gradients of target RGB
        gx = np.zeros_like(rgbt)
        gy = np.zeros_like(rgbt)
        gx[:, 1:-1] = 0.5 * (rgbt[:, 2:] - rgbt[:, :-2])
        gy[1:-1, :] = 0.5 * (rgbt[2:, :] - rgbt[:-2, :])

        # Gradients of target inverse depth (disparity)
        dt_raw = np.where(inlt, 1.0 / np.maximum(zt_raw, 10.0), 0.0)
        g, b = 1.0, 0.0
        c0 = 0.0

        for it in range(12):
            R, tv = T[:3, :3], T[:3, 3]
            Pc = P0 @ R.T + tv
            Zc = Pc[..., 2]
            u = fx * Pc[..., 0] / Zc + cx
            v = fy * Pc[..., 1] / Zc + cy
            inb = (u >= 1.5) & (u <= W - 2.5) & (v >= 1.5) & (v <= H - 2.5) & (Zc > 12.0)

            # Sample target RGB & gradients
            ct_s = np.stack([map_coordinates(rgbt[..., ch], [v, u], order=1, mode="nearest")
                             for ch in range(3)], axis=-1)
            gx_s = np.stack([map_coordinates(gx[..., ch], [v, u], order=1, mode="nearest")
                             for ch in range(3)], axis=-1)
            gy_s = np.stack([map_coordinates(gy[..., ch], [v, u], order=1, mode="nearest")
                             for ch in range(3)], axis=-1)
            gt_s = map_coordinates(glintt.astype(np.float64), [v, u], order=1, mode="nearest") > 0.1

            # Update affine radiometry every 2 iterations
            if it % 2 == 0:
                m_rad = inb & valid_col0 & (~gt_s)
                g, b = _estimate_affine_radiometry(rgb0, ct_s, m_rad)

            # Sample target disparity (outlier/zero-free bilinear)
            d_num = map_coordinates(dt_raw, [v, u], order=1, mode="nearest")
            d_den = map_coordinates(inlt.astype(np.float64), [v, u], order=1, mode="nearest")
            ok_d = inb & valid_geo0 & (d_den > 0.92)
            dt_s = np.where(ok_d, d_num / np.maximum(d_den, 1e-6), 0.0)

            # Build coupled 7-DOF system: [dw(3), dt(3), dc0(1)]
            H_sys = np.zeros((7, 7), dtype=np.float64)
            g_sys = np.zeros(7, dtype=np.float64)

            # 1) Photometric residuals: ct(u(T), v(T)) - (g * rgb0 + b)
            m_pho = inb & valid_col0 & (~gt_s)
            if m_pho.sum() > 80:
                X = Pc[m_pho, 0]
                Y = Pc[m_pho, 1]
                Z = Pc[m_pho, 2]
                invZ = 1.0 / Z
                invZ2 = invZ * invZ
                # du/dPc, dv/dPc (M, 3)
                du_dP = np.stack([fx * invZ, np.zeros_like(Z), -fx * X * invZ2], axis=-1)
                dv_dP = np.stack([np.zeros_like(Z), fy * invZ, -fy * Y * invZ2], axis=-1)
                # dPc/d[dw, dt]: dPc = [dw]x Pc + dt = -Pc x dw + dt
                # So row for a^T dPc is [ (Pc x a)^T, a^T ]
                P_m = Pc[m_pho]
                du_dw = np.cross(P_m, du_dP)
                dv_dw = np.cross(P_m, dv_dP)
                r_c = ct_s[m_pho] - (g * rgb0[m_pho] + b)  # (M, 3)
                # Asymmetric robust weight to suppress unmasked glints
                r_l2 = np.sqrt(np.mean(r_c * r_c, axis=-1))
                w_p = np.where(np.mean(r_c, axis=-1) > 0.04, 0.02, 1.0) / np.maximum(r_l2, 0.015)
                w_p *= 1.0 / (0.025 ** 2)  # photometric weighting
                for ch in range(3):
                    gxc = gx_s[m_pho, ch:ch + 1]
                    gyc = gy_s[m_pho, ch:ch + 1]
                    J_c = np.hstack([gxc * du_dw + gyc * dv_dw,
                                     gxc * du_dP + gyc * dv_dP])  # (M, 6)
                    Jw = J_c.T * w_p
                    H_sys[:6, :6] += Jw @ J_c
                    g_sys[:6] -= Jw @ r_c[:, ch]

            # 2) Geometric disparity residuals: (1/Zc + c0) - dt_s ≈ 0 (only global c0!)
            if ok_d.sum() > 80:
                P_g = Pc[ok_d]
                Z = P_g[:, 2]
                invZ = 1.0 / Z
                invZ2 = invZ * invZ
                r_d = (invZ + c0) - dt_s[ok_d]
                # Convert disparity residual to mm-equivalent scale for Huber
                r_mm = r_d * (Z * Z)
                w_g = (1.0 / np.maximum(np.abs(r_mm), 0.20)) * (Z * Z) ** 2 / (0.20 ** 2)
                # d(1/Zc)/dPc = [0, 0, -1/Z^2]
                dinvZ_dP = np.stack([np.zeros_like(Z), np.zeros_like(Z), -invZ2], axis=-1)
                dinvZ_dw = np.cross(P_g, dinvZ_dP)
                J_g = np.hstack([dinvZ_dw, dinvZ_dP, np.ones((len(Z), 1), dtype=np.float64)])
                Jw = J_g.T * w_g
                H_sys += Jw @ J_g
                g_sys -= Jw @ r_d

            # Mild damping + weak prior anchor
            H_sys += np.diag([1e2, 1e2, 1e2, 1e1, 1e1, 1e1, 1e4])
            try:
                dx = np.linalg.solve(H_sys, g_sys)
            except np.linalg.LinAlgError:
                break
            step_rot = np.clip(dx[:3], -0.08, 0.08)
            step_tr = np.clip(dx[3:6], -1.0, 1.0)
            dR = _exp_so3(step_rot)
            T[:3, :3] = dR @ R
            T[:3, 3] = dR @ tv + step_tr
            T = _project_se3(T)
            c0 = float(np.clip(c0 + dx[6], -3e-3, 3e-3))
            if np.linalg.norm(step_rot) < 1e-5 and np.linalg.norm(step_tr) < 1e-4:
                break

        poses[t] = T
        gains[t] = g
        blacks[t] = b
        disp_c0[t] = c0

    state = {"gains": gains, "blacks": blacks, "disp_c0": disp_c0}
    return poses, state
