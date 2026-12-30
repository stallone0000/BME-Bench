"""Control 4 (strong-competent-baseline):
A genuinely competent, bug-free classical multi-stage solver:
- Uses affine_pre_to_post_mm initialization
- Refines 12-DOF affine via robust Huber-weighted Gauss-Newton on valid tissue (follow == 0)
- Estimates smooth multiplicative bias field + scale/offset per channel
- Estimates interleaved 4-packet 3D translations t[m, k] and gains a[m, k] (zero-sum)
- Estimates smooth diffeomorphic nonrigid displacement g(y) via coarse-to-fine regularized Gauss-Newton
- Inverts g -> f via exact Newton trilinear inversion
HOWEVER, it uses standard myopic alternating updates and DOES NOT jointly decouple opposite-polarity
phase-encoding susceptibility distortion +/- B(y) e alongside g(y) and packet motion, nor does it model
the localized surgical-bed radial expansion basis across the missing-tissue cavity!
"""
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates


def affine_pre_to_post_mm(parameters, centre):
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    a = np.eye(4)
    a[:3, :3] = matrix
    a[:3, 3] = translation + centre - matrix @ centre
    return a


def _invert_field_newton(g, spacing, n_iter=16):
    shape = g.shape[:3]
    sp = np.asarray(spacing, dtype=np.float64)
    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    x = idx * sp
    y = x - g
    Dg = np.empty(shape + (3, 3), dtype=np.float64)
    for a in range(3):
        for b in range(3):
            Dg[..., a, b] = np.gradient(g[..., a], sp[b], axis=b, edge_order=1)
        Dg[..., a, a] += 1.0
    Jinv_grid = np.linalg.inv(Dg)
    for it in range(n_iter):
        q = np.moveaxis(y / sp, -1, 0)
        gy = np.stack([map_coordinates(g[..., d], q, order=1, mode="nearest") for d in range(3)], axis=-1)
        res = (y + gy) - x
        if float(np.max(np.abs(res))) < 1e-8:
            break
        iy = np.clip(np.rint(y / sp).astype(np.int64), 0, np.array(shape) - 1)
        step = np.einsum("...ij,...j->...i", Jinv_grid[iy[..., 0], iy[..., 1], iy[..., 2]], res)
        y = y - (0.85 if it < 5 else 1.0) * step
    return y - x


def _estimate_bias_scale_offset(warped, post_m, valid, sp):
    """Estimate smooth multiplicative bias + offset via low-pass ratio + linear fit."""
    w_v = warped[valid]
    p_v = post_m[valid]
    if w_v.size < 30:
        return np.ones_like(warped), 1.0, 0.0
    # Robust linear scale/offset
    wm, pm = float(np.mean(w_v)), float(np.mean(p_v))
    sc = float(np.sum((w_v - wm) * (p_v - pm)) / (np.sum((w_v - wm) ** 2) + 1e-8))
    sc = float(np.clip(sc, 0.75, 1.30))
    off = float(np.clip(pm - sc * wm, -0.08, 0.08))
    # Smooth ratio for receive bias
    sig = tuple(np.maximum(38.0 / sp, 2.0))
    num = gaussian_filter(np.where(valid, (post_m - off) * warped, 0.0), sigma=sig, mode="nearest")
    den = gaussian_filter(np.where(valid, warped * warped, 0.0), sigma=sig, mode="nearest") + 1e-4
    bias = np.clip(num / (sc * den), 0.72, 1.32)
    return bias, sc, off


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    sp = np.asarray(spacing, dtype=np.float64)
    shape = pre.shape[1:]
    aff_fwd = affine_pre_to_post_mm(parameters, centre)
    aff_inv = np.linalg.inv(aff_fwd)

    idx = np.indices(shape, dtype=np.float64).transpose(1, 2, 3, 0)
    phys = idx * sp
    c = np.asarray(centre, dtype=np.float64)
    pre64 = pre.astype(np.float64)
    post64 = post.astype(np.float64)

    # Precompute cubic-interpolable gradients of pre
    grads = np.zeros((2,) + shape + (3,), dtype=np.float64)
    for m in range(2):
        for d in range(3):
            grads[m, ..., d] = np.gradient(pre64[m], sp[d], axis=d, edge_order=1)

    valid = binary_erosion(post[0] > 0, iterations=1) & (follow == 0)
    k_idx = [
        np.broadcast_to((np.arange(shape[2]) % 4)[None, None, :], shape),
        np.broadcast_to((np.arange(shape[1]) % 4)[None, :, None], shape),
    ]

    # Stage 1: Refine 12-DOF inverse affine A_inv (3x3) + b_inv (3)
    A = aff_inv[:3, :3].copy()
    b = aff_inv[:3, 3].copy()
    t_pkt = np.zeros((2, 4, 3), dtype=np.float64)
    a_pkt = np.zeros((2, 4), dtype=np.float64)
    bias = [np.ones(shape), np.ones(shape)]
    scale = [1.0, 1.0]
    offset = [0.0, 0.0]

    pts_v = phys[valid] - c  # (N, 3)

    for outer in range(5):
        g = np.einsum("ij,...j->...i", A - np.eye(3), phys) + b
        # Update bias/scale/offset + packet gains/translations
        for m in range(2):
            km = k_idx[m]
            p_m = phys + g + t_pkt[m][km]
            q_m = np.moveaxis(p_m / sp, -1, 0)
            w_m = map_coordinates(pre64[m], q_m, order=3, mode="nearest", prefilter=True)
            if outer in (0, 2, 4):
                bias[m], scale[m], offset[m] = _estimate_bias_scale_offset(
                    w_m * (1.0 + a_pkt[m][km]), post64[m], valid, sp
                )
            # Update packet translations t[m, k] and gains a[m, k] with zero-sum projection
            pred_base = scale[m] * bias[m] * w_m
            gm = np.stack([map_coordinates(grads[m, ..., d], q_m, order=1, mode="nearest") for d in range(3)], axis=-1)
            gm *= (scale[m] * bias[m] * (1.0 + a_pkt[m][km]))[..., None]
            for k in range(4):
                mk = valid & (km == k)
                if int(mk.sum()) < 25:
                    continue
                res = pred_base[mk] * (1.0 + a_pkt[m, k]) + offset[m] - post64[m][mk]
                # Huber weights
                rw = 1.0 / np.maximum(1.0, np.abs(res) / 0.04)
                J = np.column_stack([gm[mk], pred_base[mk]])  # (Nk, 4)
                H = J.T @ (rw[:, None] * J) + np.diag([1e-3, 1e-3, 1e-3, 1e-2])
                rhs = -J.T @ (rw * res)
                dp = np.linalg.solve(H, rhs)
                t_pkt[m, k] += np.clip(dp[:3], -1.5, 1.5)
                a_pkt[m, k] += float(np.clip(dp[3], -0.08, 0.08))
            t_pkt[m] -= np.mean(t_pkt[m], axis=0, keepdims=True)
            a_pkt[m] -= np.mean(a_pkt[m])
            a_pkt[m] = np.clip(a_pkt[m], -0.14, 0.14)
            a_pkt[m] -= np.mean(a_pkt[m])

        # Gauss-Newton update for 12-DOF affine
        H12 = np.eye(12) * 1e-3
        rhs12 = np.zeros(12)
        for m in range(2):
            km = k_idx[m]
            p_m = phys + g + t_pkt[m][km]
            q_m = np.moveaxis(p_m / sp, -1, 0)
            w_m = map_coordinates(pre64[m], q_m, order=3, mode="nearest", prefilter=True)
            gain = scale[m] * bias[m] * (1.0 + a_pkt[m][km])
            res = (gain * w_m + offset[m] - post64[m])[valid]
            rw = 1.0 / np.maximum(1.0, np.abs(res) / 0.04)
            gm = np.stack([map_coordinates(grads[m, ..., d], q_m, order=1, mode="nearest") for d in range(3)], axis=-1)[valid]
            gm *= gain[valid, None]
            # Build 12-col Jacobian for delta_A (row-major) and delta_b
            J12 = np.empty((pts_v.shape[0], 12), dtype=np.float64)
            for row in range(3):
                J12[:, 3 * row : 3 * row + 3] = gm[:, row : row + 1] * pts_v
            J12[:, 9:12] = gm
            H12 += J12.T @ (rw[:, None] * J12)
            rhs12 -= J12.T @ (rw * res)
        dp12 = np.linalg.solve(H12, rhs12)
        dA = dp12[:9].reshape(3, 3)
        db = dp12[9:12]
        A += 0.8 * dA
        b += 0.8 * (db - dA @ c)

    # Stage 2: Smooth coarse-to-fine nonrigid field g(y) (myopic, NO opposite-polarity B(y) separation!)
    g = np.einsum("ij,...j->...i", A - np.eye(3), phys) + b
    for sig_mm, lr in [(28.0, 0.55), (22.0, 0.50), (18.0, 0.45), (16.0, 0.40), (16.0, 0.35)]:
        num = np.zeros(shape + (3,), dtype=np.float64)
        H_diag = np.full(shape + (3,), 0.03, dtype=np.float64)
        for m in range(2):
            km = k_idx[m]
            p_m = phys + g + t_pkt[m][km]
            q_m = np.moveaxis(p_m / sp, -1, 0)
            w_m = map_coordinates(pre64[m], q_m, order=3, mode="nearest", prefilter=True)
            gain = scale[m] * bias[m] * (1.0 + a_pkt[m][km])
            res = gain * w_m + offset[m] - post64[m]
            rw = np.where(valid, 1.0 / np.maximum(1.0, np.abs(res) / 0.035), 0.0)
            gm = np.stack([map_coordinates(grads[m, ..., d], q_m, order=1, mode="nearest") for d in range(3)], axis=-1)
            gm *= gain[..., None]
            num -= (rw * res)[..., None] * gm
            H_diag += rw[..., None] * (gm ** 2)
        # Smooth numerator & denominator (variational Gaussian-kernel smoothing extrapolates into cavity)
        sig_v = tuple(np.maximum(sig_mm / sp, 1.2))
        for d in range(3):
            s_num = gaussian_filter(num[..., d], sigma=sig_v, mode="nearest")
            s_den = gaussian_filter(H_diag[..., d], sigma=sig_v, mode="nearest") + 1e-3
            g[..., d] += lr * np.clip(s_num / s_den, -2.0, 2.0)

    f = _invert_field_newton(g, sp)
    return f.astype(np.float64), g.astype(np.float64)
