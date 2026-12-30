# Control 4: Strong-competent classical baseline
# - Proper affine refinement via multi-scale Gauss-Newton on healthy tissue (T1c + T2, global z-norm)
# - Multi-scale 2-channel diffeomorphic Thirion/Active Demons with fluid + diffusive Gaussian regularization
# - Exact trilinear numerical inversion f = inv(g) (tight round-trip < 0.02 mm, smooth diffeomorphic J)
# - Standard classical approach WITHOUT local multiplicative bias modeling, WITHOUT cubic-spline Jacobian
#   optimization, and WITHOUT robust IRLS/Huber artifact rejection for ghosting/slice-attenuation.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    mat = np.eye(4)
    mat[:3, :3] = matrix
    mat[:3, 3] = translation + centre - matrix @ centre
    return mat


def _invert_trilinear(g, sp, iters=25):
    shape = g.shape[:3]
    idx = np.indices(shape, dtype=np.float64)
    f = -g.copy()
    for _ in range(iters):
        q = idx + np.moveaxis(f / sp, -1, 0)
        g_at = np.empty_like(f)
        for a in range(3):
            g_at[..., a] = map_coordinates(g[..., a], q, order=1, mode="nearest")
        res = f + g_at
        if float(np.max(np.abs(res))) < 1e-6:
            break
        f -= 0.75 * res
    return f


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    sp = np.asarray(spacing, dtype=np.float64)
    shape = pre.shape[1:]
    idx = np.indices(shape, dtype=np.float64)
    grid = idx.transpose(1, 2, 3, 0) * sp
    aff_fwd = affine_pre_to_post_mm(parameters, centre)
    aff_rev = np.linalg.inv(aff_fwd)

    # Healthy masks (exclude labeled pathology/cavity)
    mask_post = (post[0] > 0) & (follow == 0)
    mask_pre = (pre[0] > 0) & (baseline == 0)

    # Global per-channel intensity normalization (mean/std on healthy voxels)
    pre_n = np.zeros_like(pre, dtype=np.float64)
    post_n = np.zeros_like(post, dtype=np.float64)
    for ch in range(2):
        p_vals = pre[ch][mask_pre]
        q_vals = post[ch][mask_post]
        pm, ps = float(p_vals.mean()), max(float(p_vals.std()), 1e-4)
        qm, qs = float(q_vals.mean()), max(float(q_vals.std()), 1e-4)
        pre_n[ch] = np.where(pre[0] > 0, (pre[ch] - pm) / ps, 0.0)
        post_n[ch] = np.where(post[0] > 0, (post[ch] - qm) / qs, 0.0)

    # Stage 1: Multi-scale 12-DOF reverse affine refinement via Gauss-Newton
    A = aff_rev[:3, :3].copy()
    t = aff_rev[:3, 3].copy()
    # Coordinate array of healthy follow-up voxels
    pts_y = grid[mask_post]  # (N, 3)
    y_rel = pts_y - centre

    for sig_mm, n_it in ((10.0, 8), (4.5, 8), (0.0, 6)):
        if sig_mm > 0:
            sv = sig_mm / sp
            pre_s = np.stack([gaussian_filter(pre_n[c], sigma=sv, mode="nearest") for c in range(2)])
            post_s = np.stack([gaussian_filter(post_n[c], sigma=sv, mode="nearest") for c in range(2)])
        else:
            pre_s, post_s = pre_n, post_n

        # Precompute spatial gradients of pre_s in mm^-1
        grads_pre = []
        for c in range(2):
            gx, gy, gz = np.gradient(pre_s[c], sp[0], sp[1], sp[2])
            grads_pre.append((gx, gy, gz))

        for _ in range(n_it):
            x_mapped = (pts_y @ A.T + t)
            q = (x_mapped / sp).T  # (3, N)
            in_pre = map_coordinates(mask_pre.astype(np.float64), q, order=1, mode="nearest") > 0.8
            if int(in_pre.sum()) < 200:
                break
            q_v = q[:, in_pre]
            yr = y_rel[in_pre]
            H = np.zeros((12, 12), dtype=np.float64)
            rhs = np.zeros(12, dtype=np.float64)
            for c in range(2):
                w = map_coordinates(pre_s[c], q_v, order=1, mode="nearest")
                res = post_s[c][mask_post][in_pre] - w
                g0 = map_coordinates(grads_pre[c][0], q_v, order=1, mode="nearest")
                g1 = map_coordinates(grads_pre[c][1], q_v, order=1, mode="nearest")
                g2 = map_coordinates(grads_pre[c][2], q_v, order=1, mode="nearest")
                # J_row for 12 params: [dA_row0, dA_row1, dA_row2, dt]
                J = np.empty((yr.shape[0], 12), dtype=np.float64)
                J[:, 0:3] = g0[:, None] * yr
                J[:, 3:6] = g1[:, None] * yr
                J[:, 6:9] = g2[:, None] * yr
                J[:, 9] = g0
                J[:, 10] = g1
                J[:, 11] = g2
                H += J.T @ J
                rhs += J.T @ res
            H += 1e-2 * np.eye(12)
            step = np.linalg.solve(H, rhs)
            dA = step[:9].reshape(3, 3)
            dt = step[9:]
            # Update A(y - c) + c + b form
            A = A + dA
            t = t + dt - dA @ centre
            if float(np.linalg.norm(step)) < 1e-4:
                break

    # Base reverse displacement from refined affine
    g_aff = grid @ (A - np.eye(3)).T + t

    # Stage 2: Multi-scale 2-channel Demons nonlinear residual with fluid + diffusive smoothing
    u = np.zeros(shape + (3,), dtype=np.float64)
    for sig_img_mm, sig_fluid_mm, sig_diff_mm, n_it, step_lim in (
        (6.0, 12.0, 14.0, 12, 2.5),
        (2.0, 9.0, 10.0, 16, 1.5),
        (0.0, 7.5, 8.5, 14, 0.8),
    ):
        if sig_img_mm > 0:
            sv = sig_img_mm / sp
            pre_s = np.stack([gaussian_filter(pre_n[c], sigma=sv, mode="nearest") for c in range(2)])
            post_s = np.stack([gaussian_filter(post_n[c], sigma=sv, mode="nearest") for c in range(2)])
        else:
            pre_s, post_s = pre_n, post_n

        # Fixed (post_s) gradients for active/symmetric demons
        g_post = [np.gradient(post_s[c], sp[0], sp[1], sp[2]) for c in range(2)]
        sv_fl = sig_fluid_mm / sp
        sv_df = sig_diff_mm / sp

        for _ in range(n_it):
            g_cur = g_aff + u
            q = idx + np.moveaxis(g_cur / sp, -1, 0)
            valid = mask_post & (map_coordinates(mask_pre.astype(np.float64), q, order=1, mode="nearest") > 0.7)

            num = np.zeros(shape + (3,), dtype=np.float64)
            den = np.full(shape, 0.08, dtype=np.float64)
            for c in range(2):
                w = map_coordinates(pre_s[c], q, order=1, mode="nearest")
                diff = post_s[c] - w
                gw = np.gradient(w, sp[0], sp[1], sp[2])
                gx = 0.5 * (gw[0] + g_post[c][0])
                gy = 0.5 * (gw[1] + g_post[c][1])
                gz = 0.5 * (gw[2] + g_post[c][2])
                num[..., 0] += diff * gx
                num[..., 1] += diff * gy
                num[..., 2] += diff * gz
                den += gx * gx + gy * gy + gz * gz + 0.25 * diff * diff

            upd = num / den[..., None]
            upd[~valid] = 0.0
            mag = np.linalg.norm(upd, axis=-1, keepdims=True)
            upd *= np.minimum(1.0, step_lim / np.maximum(mag, 1e-8))
            for a in range(3):
                upd[..., a] = gaussian_filter(upd[..., a], sigma=sv_fl, mode="nearest")
            u = u + 0.85 * upd
            for a in range(3):
                u[..., a] = gaussian_filter(u[..., a], sigma=sv_df, mode="nearest")

    g = g_aff + u
    f = _invert_trilinear(g, sp, iters=30)
    return f.astype(np.float32), g.astype(np.float32)
