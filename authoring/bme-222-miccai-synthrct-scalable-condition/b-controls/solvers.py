"""Independent joint multi-slab reference solver + strong-competent wrong controls (blind to solution/)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


class _ProtectedBase:
    def _build_svf_canvas(
        self,
        raw_grouped: torch.Tensor,
        *,
        stride: int | None = None,
    ) -> torch.Tensor:
        slab_depth = raw_grouped.shape[3]
        stride = slab_depth // 2 if stride is None else int(stride)
        stitched_depth = slab_depth + stride
        blocks = []
        for slab_index in range(2):
            start = slab_index * stride
            end = start + slab_depth
            pad_before = start
            pad_after = stitched_depth - end
            blocks.append(
                F.pad(
                    raw_grouped[:, slab_index],
                    (0, 0, 0, 0, pad_before, pad_after),
                )
            )
        return torch.cat(blocks, dim=1)

    def _refine_grouped_svf(
        self,
        raw_grouped: torch.Tensor,
        moving_context: torch.Tensor,
        refiner: nn.Module,
        *,
        stride: int | None = None,
    ) -> torch.Tensor:
        slab_depth = raw_grouped.shape[3]
        stride = slab_depth // 2 if stride is None else int(stride)
        overlap = slab_depth - stride
        if overlap <= 0:
            raise ValueError(
                f"Overlap refinement requires stride < slab depth, got stride={stride}, "
                f"depth={slab_depth}."
            )
        svf_canvas = self._build_svf_canvas(raw_grouped, stride=stride)
        residual_full = refiner(torch.cat([svf_canvas, moving_context], dim=1))
        residual_overlap = residual_full[:, :, stride:slab_depth]
        left = raw_grouped[:, 0]
        right = raw_grouped[:, 1]
        left_prefix = left[:, :, :stride]
        baseline_overlap = 0.5 * (left[:, :, stride:slab_depth] + right[:, :, :overlap])
        right_suffix = right[:, :, overlap:]
        return torch.cat(
            [left_prefix, baseline_overlap + residual_overlap, right_suffix],
            dim=2,
        )


def _poly2_basis_local(valid_len: int, L: int, H: int, W: int, n_terms: int = 10) -> np.ndarray:
    """Slab-local normalized degree-<=2 basis (valid_len, H, W, n_terms) on [-1, 1]^3."""
    z = np.linspace(-1.0, 1.0, L, dtype=np.float64)[:valid_len]
    y = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    full = np.stack([np.ones_like(Z), Z, Y, X, Z * Z, Z * Y, Z * X, Y * Y, Y * X, X * X], axis=-1)
    return full[..., :n_terms]


def _poly2_basis_global(D: int, H: int, W: int, n_terms: int = 10) -> np.ndarray:
    z = np.linspace(-1.0, 1.0, D, dtype=np.float64)
    y = np.linspace(-1.0, 1.0, H, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    full = np.stack([np.ones_like(Z), Z, Y, X, Z * Z, Z * Y, Z * X, Y * Y, Y * X, X * X], axis=-1)
    return full[..., :n_terms]


def _face_blend_weights(L: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Return smooth feather weights (w_left, w_right) on overlap [0..K-1], summing to 1."""
    j_ov = np.arange(K, dtype=np.float64)
    s_left = 0.045 + 0.35 * np.exp(-(K - 1.0 - j_ov) / 1.35)
    s_right = 0.045 + 0.35 * np.exp(-j_ov / 1.35)
    wl = 1.0 / (s_left ** 2)
    wr = 1.0 / (s_right ** 2)
    s = wl + wr
    return wl / s, wr / s


def _assemble_slabs_feathered(slabs: np.ndarray, D: int, feathered: bool = True) -> np.ndarray:
    """Assemble (S, M_or_T, 3, L, H, W) into (M_or_T, 3, D, H, W) using feathered or 50/50 overlap."""
    S, B, _, L, H, W = slabs.shape
    K = L // 2
    padded = (S - 1) * K + L
    out = np.zeros((B, 3, padded, H, W), dtype=np.float64)
    out[:, :, :K] = slabs[0, :, :, :K]
    if feathered:
        wl, wr = _face_blend_weights(L, K)
        wl = wl.reshape(1, 1, K, 1, 1)
        wr = wr.reshape(1, 1, K, 1, 1)
    else:
        wl = 0.5
        wr = 0.5
    for s in range(S - 1):
        out[:, :, (s + 1) * K:(s + 2) * K] = (
            wl * slabs[s, :, :, K:2 * K] + wr * slabs[s + 1, :, :, :K]
        )
    out[:, :, -K:] = slabs[-1, :, :, K:2 * K]
    return out[:, :, :D]


def _robust_mode_projection(field: np.ndarray, code: np.ndarray, robust: bool = True) -> np.ndarray:
    """Project (T, ...) onto code (T, 3) -> (3, ...)."""
    T = field.shape[0]
    C = code.astype(np.float64)
    Y = field.reshape(T, -1).astype(np.float64)
    M = np.linalg.pinv(C) @ Y
    if not robust:
        return M.reshape(3, *field.shape[1:])
    for _ in range(6):
        R = Y - C @ M
        scale = np.median(np.abs(R), axis=0, keepdims=True) * 1.4826 + 0.025
        u = np.abs(R) / (1.35 * scale)
        W = np.where(u <= 1.0, 1.0, 1.0 / (u ** 1.5))
        CW = C[:, :, None] * W[:, None, :]
        A = np.einsum("tin,tj->nij", CW, C)
        A[:, 0, 0] += 1e-6
        A[:, 1, 1] += 1e-6
        A[:, 2, 2] += 1e-6
        b = np.einsum("tin,tn->ni", CW, Y)
        M = np.linalg.solve(A, b[:, :, None])[:, :, 0].T
    return M.reshape(3, *field.shape[1:])


def _compartment_smooth_once(modes: np.ndarray, lung: np.ndarray, spacing: np.ndarray, sigma_mm: float = 2.6) -> np.ndarray:
    """Single-pass 2-compartment local linear Gaussian denoiser preserving sharp transition across lung."""
    sig_vox = np.clip(sigma_mm / spacing.astype(np.float64), 0.75, 2.6)
    f = lung.astype(np.float64)
    g = 1.0 - f
    w_ff = gaussian_filter(f * f, sigma=sig_vox, mode="nearest")
    w_fg = gaussian_filter(f * g, sigma=sig_vox, mode="nearest")
    w_gg = gaussian_filter(g * g, sigma=sig_vox, mode="nearest")
    eps = 1e-3
    a11 = w_ff + eps
    a12 = w_fg
    a22 = w_gg + eps
    det = a11 * a22 - a12 * a12

    out = np.empty_like(modes, dtype=np.float64)
    for m in range(modes.shape[0]):
        for a in range(3):
            v = modes[m, a].astype(np.float64)
            bf = gaussian_filter(f * v, sigma=sig_vox, mode="nearest")
            bg = gaussian_filter(g * v, sigma=sig_vox, mode="nearest")
            u_f = (a22 * bf - a12 * bg) / det
            u_g = (-a12 * bf + a11 * bg) / det
            v_bar = gaussian_filter(v, sigma=sig_vox, mode="nearest")
            u_f = (w_ff * u_f + eps * v_bar) / (w_ff + eps)
            u_g = (w_gg * u_g + eps * v_bar) / (w_gg + eps)
            out[m, a] = f * u_f + g * u_g
    return out


def _compartment_smooth(modes: np.ndarray, lung: np.ndarray, spacing: np.ndarray, sigma_mm: float = 2.6) -> np.ndarray:
    """Bias-corrected (twicing) 2-compartment denoiser: cancels O(sigma^2 Laplacian) smoothing bias!"""
    s1 = _compartment_smooth_once(modes, lung, spacing, sigma_mm=sigma_mm)
    s2 = _compartment_smooth_once(modes - s1, lung, spacing, sigma_mm=sigma_mm)
    return s1 + s2


def _isotropic_smooth(modes: np.ndarray, spacing: np.ndarray, sigma_mm: float = 2.6) -> np.ndarray:
    sig_vox = np.clip(sigma_mm / spacing.astype(np.float64), 0.75, 2.6)
    out = np.empty_like(modes, dtype=np.float64)
    for m in range(modes.shape[0]):
        for a in range(3):
            v = modes[m, a].astype(np.float64)
            s1 = gaussian_filter(v, sigma=sig_vox, mode="nearest")
            s2 = gaussian_filter(v - s1, sigma=sig_vox, mode="nearest")
            out[m, a] = s1 + s2
    return out


def _weighted_huber_irls(X: np.ndarray, y: np.ndarray, base_w: np.ndarray, robust: bool = True, iters: int = 8) -> np.ndarray:
    w = base_w.copy()
    reg = 1e-8 * np.eye(X.shape[1], dtype=np.float64)
    Xw = X * w[:, None]
    beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y)
    if not robust:
        return beta
    for _ in range(iters):
        r = y - X @ beta
        mad = np.median(np.abs(r)) * 1.4826 + 1e-6
        delta = 1.5 * mad
        abs_r = np.abs(r)
        rw = np.where(abs_r <= delta, 1.0, (delta / abs_r) ** 1.5)
        w = base_w * rw
        Xw = X * w[:, None]
        beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ y)
    return beta


def _solve_joint_multislab(
    raw: np.ndarray,
    code: np.ndarray,
    nav: np.ndarray,
    valid: np.ndarray,
    spacing: np.ndarray,
    D: int,
    *,
    robust: bool = True,
    feathered: bool = True,
    nav_mode: str = "exact",  # "exact", "velocity", "bch1"
    n_poly: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint multi-slab polynomial + nonlinear navigator calibration in the 3-mode subspace!

    Step 1: On each slab s independently, project out the 5D nullspace of `code` (since true velocity
            is identically zero in null(code^T)!) to remove nullspace drift cleanly on every slab.
    Step 2: Project each slab robustly onto the 3 velocity modes -> raw_modes (S, 3, 3, L, H, W).
            Now there are ONLY S * 3 * n_poly polynomial drift parameters per component a!
    Step 3: Solve ALL S slabs' polynomial parameters JOINTLY minimizing:
            - Weighted robust overlap discrepancy across all S-1 overlaps, AND
            - Robust endpoint discrepancy ||exp(v(theta)) - nav|| across ALL valid navigators
              via damped Gauss-Newton through exact 7-step integrate_svf!
    Returns:
        cal_slabs: (S, T, 3, L, H, W) calibrated slab velocities
        modes_cal: (3, 3, D, H, W) assembled mode velocities
    """
    from transform import SpatialTransform, integrate_svf

    S, T, _, L, H, W = raw.shape
    K = L // 2
    C = code.astype(np.float64)  # (T, 3)

    # Basis per slab in slab-local normalized coords [-1, 1]^3 (super well-conditioned!)
    B_slabs = []
    valid_lens = []
    for s in range(S):
        vlen = min(L, D - s * K)
        valid_lens.append(vlen)
        B_slabs.append(_poly2_basis_local(vlen, L, H, W, n_terms=n_poly))  # (vlen, H, W, P)

    # Step 1 & 2: Remove 5D nullspace drift per slab, and extract 3 mode slabs
    # Using QR decomposition of C: C = Q_c @ R_c, with Q_null (T, 5) orthogonal to C
    Q_full, _ = np.linalg.qr(C, mode="complete")
    Q_null = Q_full[:, 3:]  # (T, 5)

    # Project each slab onto the 3 modes (Wait: before removing per-slab drift, each state t
    # has its own independent polynomial drift P_{s,t,a}, so the linear combination
    # pinv(C) @ raw[s] = true_mode + (pinv(C) @ P_s) + noise + blobs!
    # Wait: if a coherent blob lands on 1 state t, robust_mode_projection across T=8 states
    # doesn't work BEFORE removing the 5D nullspace drift P_null, because P_null makes the
    # 8 states disagree in the 5D nullspace!
    # SO FIRST remove the 5D nullspace degree-2 polynomial from each slab s via robust IRLS!)
    raw_clean_null = raw.astype(np.float64).copy()
    j_idx = np.arange(L, dtype=np.float64)
    dist_face = np.minimum(j_idx, L - 1 - j_idx)
    w_slab_j = 1.0 / ((0.045 + 0.35 * np.exp(-dist_face / 1.35)) ** 2)
    w_slab_j /= np.mean(w_slab_j)

    raw_modes = np.zeros((S, 3, 3, L, H, W), dtype=np.float64)
    for s in range(S):
        vlen = valid_lens[s]
        Bs = B_slabs[s].reshape(-1, n_poly)  # (vlen*H*W, P)
        bw = np.broadcast_to(w_slab_j[:vlen, None, None], (vlen, H, W)).ravel()

        # Fit and subtract degree-2 poly on the 5 nullspace channels (where true_v == 0!)
        for a in range(3):
            Y_s = raw_clean_null[s, :, a, :vlen].reshape(T, -1)  # (T, N)
            Y_null = Q_null.T @ Y_s  # (5, N)
            for k_null in range(5):
                beta_k = _weighted_huber_irls(Bs, Y_null[k_null], bw, robust=robust, iters=6)
                drift_k = Bs @ beta_k
                # Subtract Q_null[:, k_null] * drift_k from Y_s
                Y_s -= np.outer(Q_null[:, k_null], drift_k)
            raw_clean_null[s, :, a, :vlen] = Y_s.reshape(T, vlen, H, W)

        # Now nullspace drift is GONE, so the ONLY residuals in null(C^T) are scatter + coherent blobs!
        # Robust mode projection across T=8 states now cleanly rejects coherent blobs!
        raw_modes[s, :, :, :vlen] = _robust_mode_projection(
            raw_clean_null[s, :, :, :vlen], C, robust=robust
        )

    # Step 3: Build JOINT normal equations for all S slabs' 3-mode polynomials!
    # Unknowns per component a: theta_a of shape (S, 3, P) -> vector of size N_param = S * 3 * P
    P = n_poly
    N_param = S * 3 * P

    # Precompute overlap normal matrix H_ov (N_param, N_param) and RHS b_ov (3, N_param)
    # Using face-weighted Huber IRLS on each overlap s -> s+1 (for each mode m & component a)
    j_ov = np.arange(K, dtype=np.float64)
    var_l = (0.045 + 0.35 * np.exp(-(K - 1.0 - j_ov) / 1.35)) ** 2
    var_r = (0.045 + 0.35 * np.exp(-j_ov / 1.35)) ** 2
    w_ov_j = 1.0 / (var_l + var_r)  # exact inverse variance (1 / mm^2)!
    # Notice: each mode m has variance ~ (pinv(C) @ pinv(C)^T)[m, m] * var_raw
    cov_mode = np.linalg.inv(C.T @ C)  # (3, 3)

    # Collect valid navigator points and their slab blending weights
    wl_f, wr_f = _face_blend_weights(L, K) if feathered else (np.full(K, 0.5), np.full(K, 0.5))

    idx_list = []
    for t in range(T):
        pts = np.argwhere(valid[t] > 0.5)
        for p in pts:
            idx_list.append((t, int(p[0]), int(p[1]), int(p[2])))
    K_pts = len(idx_list)
    t_arr = np.array([x[0] for x in idx_list], dtype=np.int64)
    d_arr = np.array([x[1] for x in idx_list], dtype=np.int64)
    h_arr = np.array([x[2] for x in idx_list], dtype=np.int64)
    w_arr = np.array([x[3] for x in idx_list], dtype=np.int64)
    nav_pts = nav[t_arr, :, d_arr, h_arr, w_arr].astype(np.float64)  # (K_pts, 3)

    # Build navigator design matrix X_nav of shape (K_pts, N_param):
    # At voxel (d, h, w), assembled velocity v(t, a, d, h, w) = sum_{s covering d} alpha_s(d) * sum_m C[t, m] * (raw_modes[s,m] - B_s @ theta[s,m])
    X_nav = np.zeros((K_pts, N_param), dtype=np.float64)
    for k_pt in range(K_pts):
        t, d, h, w = t_arr[k_pt], d_arr[k_pt], h_arr[k_pt], w_arr[k_pt]
        # Which slab(s) contribute to slice d in the assembled volume?
        if d < K:
            contribs = [(0, d, 1.0)]
        elif d >= S * K:
            contribs = [(S - 1, d - (S - 1) * K, 1.0)]
        else:
            s_left = d // K - 1
            s_right = s_left + 1
            j_ov_loc = d - (s_left + 1) * K
            contribs = [
                (s_left, K + j_ov_loc, float(wl_f[j_ov_loc])),
                (s_right, j_ov_loc, float(wr_f[j_ov_loc])),
            ]
        for s_c, j_c, alpha_c in contribs:
            b_vec = B_slabs[s_c][j_c, h, w]  # (P,)
            for m in range(3):
                col0 = (s_c * 3 + m) * P
                X_nav[k_pt, col0:col0 + P] += alpha_c * C[t, m] * b_vec

    # Precompute overlap normal equations per (s, m, a) with robust outlier weights against blobs
    # Overlap equation: (B_s @ theta[s, m] - B_{s+1} @ theta[s+1, m]) ≈ raw_modes[s, m, ov] - raw_modes[s+1, m, ov]
    # Weight = w_ov_j / cov_mode[m, m] (exact inverse variance in 1/mm^2!)
    # Wait: to match navigator inverse variance (1 / nav_sigma^2 ~ 1 / 0.025^2 = 1600),
    # let's scale overlap inverse variance naturally (w_ov_j already is in 1/mm^2 ~ 200 per voxel,
    # and there are K*H*W ~ 3000 voxels per overlap, which is exact likelihood weighting!).
    ov_data = []  # per s: (B_left_ov, B_right_ov, base_w_flat)
    for s in range(S - 1):
        B_l = B_slabs[s][K:2 * K].reshape(-1, P)        # (K*H*W, P)
        B_r = B_slabs[s + 1][:K].reshape(-1, P)         # (K*H*W, P)
        bw = np.broadcast_to(w_ov_j[:, None, None], (K, H, W)).ravel()
        ov_data.append((B_l, B_r, bw))

    # Build initial robust overlap residuals & weights per (s, m, a) by fitting a quick local diff
    ov_rob_w = np.ones((S - 1, 3, 3, K * H * W), dtype=np.float64)
    if robust:
        for s in range(S - 1):
            B_l, B_r, bw = ov_data[s]
            # On overlap, B_r and B_l span the same degree-2 space, so fitting B_r to diff finds blobs!
            for m in range(3):
                for a in range(3):
                    diff = (raw_modes[s, m, a, K:2 * K] - raw_modes[s + 1, m, a, :K]).ravel()
                    beta_tmp = _weighted_huber_irls(B_r, diff, bw, robust=True, iters=5)
                    res = diff - B_r @ beta_tmp
                    mad = np.median(np.abs(res)) * 1.4826 + 1e-4
                    delta = 1.6 * mad
                    abs_r = np.abs(res)
                    ov_rob_w[s, m, a] = np.where(abs_r <= delta, 1.0, (delta / abs_r) ** 2)

    # Assemble overlap H_ov (3, N_param, N_param) and g_ov (3, N_param)
    # Objective: 0.5 * sum_ov w * (B_l th_s - B_r th_{s+1} - diff)^2 + 0.5 * sum_nav w_nav * (v_nav - nav)^2
    # Wait: let's normalize overlap total weight gently or use exact inverse variance!
    # Exact inverse variance: each overlap voxel has var = (var_l + var_r) * cov_mode[m,m].
    # Note: because there are ~3000 overlap voxels vs ~60 navs, exact inverse variance strongly enforces
    # overlap continuity (within ~0.002 mm) while using navs to pin the global + slab quadratic modes!
    H_ov = np.zeros((3, N_param, N_param), dtype=np.float64)
    g_ov = np.zeros((3, N_param), dtype=np.float64)
    for s in range(S - 1):
        B_l, B_r, bw = ov_data[s]
        for m in range(3):
            scale_m = 1.0 / max(cov_mode[m, m], 1e-3)
            c_l = (s * 3 + m) * P
            c_r = ((s + 1) * 3 + m) * P
            for a in range(3):
                w = bw * ov_rob_w[s, m, a] * scale_m
                diff = (raw_modes[s, m, a, K:2 * K] - raw_modes[s + 1, m, a, :K]).ravel()
                Bl_w = B_l * w[:, None]
                Br_w = B_r * w[:, None]
                H_ll = Bl_w.T @ B_l
                H_rr = Br_w.T @ B_r
                H_lr = Bl_w.T @ B_r
                H_ov[a, c_l:c_l + P, c_l:c_l + P] += H_ll
                H_ov[a, c_r:c_r + P, c_r:c_r + P] += H_rr
                H_ov[a, c_l:c_l + P, c_r:c_r + P] -= H_lr
                H_ov[a, c_r:c_r + P, c_l:c_l + P] -= H_lr.T
                g_ov[a, c_l:c_l + P] += Bl_w.T @ diff
                g_ov[a, c_r:c_r + P] -= Br_w.T @ diff

    # Helper to apply theta (3, S, 3, P) [comp, slab, mode, poly] to raw_modes -> assembled modes (3, 3, D, H, W)
    def apply_theta(theta_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slabs_corr = raw_modes.copy()
        for s in range(S):
            vlen = valid_lens[s]
            Bs = B_slabs[s]  # (vlen, H, W, P)
            for m in range(3):
                for a in range(3):
                    slabs_corr[s, m, a, :vlen] -= np.tensordot(Bs, theta_mat[a, s, m], axes=([-1], [0]))
        assembled = _assemble_slabs_feathered(slabs_corr, D, feathered=feathered)
        return slabs_corr, assembled

    # Initial raw assembled velocity at navigator points (theta = 0)
    raw_assembled = _assemble_slabs_feathered(raw_modes, D, feathered=feathered)
    v_raw_cal = np.einsum("tm,madhw->tadhw", C, raw_assembled)
    v_raw_pts = v_raw_cal[t_arr, :, d_arr, h_arr, w_arr]  # (K_pts, 3)

    # Navigator inverse variance weight: 1 / (0.025^2) = 1600
    nav_inv_var = 1600.0
    reg = 1e-4 * np.eye(N_param, dtype=np.float64)

    # Step 3a: Robust linear warm-start (treating nav ≈ v)
    theta_vec = np.zeros((3, N_param), dtype=np.float64)
    w_nav = np.full(K_pts, nav_inv_var, dtype=np.float64)
    for it in range(8 if robust else 1):
        Xw = X_nav * w_nav[:, None]
        H_nav = Xw.T @ X_nav
        for a in range(3):
            rhs = g_ov[a] + Xw.T @ (v_raw_pts[:, a] - nav_pts[:, a])
            theta_vec[a] = np.linalg.solve(H_ov[a] + H_nav + reg, rhs)
        if robust:
            # Vector residual across 3 components
            pred_lin = np.stack([v_raw_pts[:, a] - X_nav @ theta_vec[a] for a in range(3)], axis=-1)
            r_norm = np.linalg.norm(pred_lin - nav_pts, axis=1)
            mad = np.median(r_norm) * 1.4826 + 1e-3
            delta = max(0.15, 2.0 * mad)
            rw = np.where(r_norm <= delta, 1.0, (delta / r_norm) ** 2)
            w_nav = nav_inv_var * rw

    if nav_mode == "bch1":
        # 1st-order BCH approximation without exact integrate_svf
        for _ in range(3):
            _, m_cur = apply_theta(theta_vec.reshape(3, S, 3, P))
            v_cur = np.einsum("tm,madhw->tadhw", C, m_cur)
            sp = spacing.astype(np.float64)
            dv_dd = np.gradient(v_cur, sp[0], axis=2, edge_order=1)
            dv_dh = np.gradient(v_cur, sp[1], axis=3, edge_order=1)
            dv_dw = np.gradient(v_cur, sp[2], axis=4, edge_order=1)
            adv = dv_dd * v_cur[:, 0:1] + dv_dh * v_cur[:, 1:2] + dv_dw * v_cur[:, 2:3]
            v_target_pts = nav_pts - 0.5 * adv[t_arr, :, d_arr, h_arr, w_arr]
            r_norm = np.linalg.norm(v_cur[t_arr, :, d_arr, h_arr, w_arr] - v_target_pts, axis=1)
            if robust:
                mad = np.median(r_norm) * 1.4826 + 1e-4
                delta = max(0.08, 1.8 * mad)
                w_nav = nav_inv_var * np.where(r_norm <= delta, 1.0, (delta / r_norm) ** 2)
            Xw = X_nav * w_nav[:, None]
            H_nav = Xw.T @ X_nav
            for a in range(3):
                rhs = g_ov[a] + Xw.T @ (v_raw_pts[:, a] - v_target_pts[:, a])
                theta_vec[a] = np.linalg.solve(H_ov[a] + H_nav + reg, rhs)

    elif nav_mode == "exact":
        # Step 3b: Exact nonlinear Gauss-Newton through 7-step integrate_svf!
        stn = SpatialTransform((D, H, W))
        scale_t = torch.from_numpy(spacing.astype(np.float32)).reshape(1, 3, 1, 1, 1)
        for it in range(12):
            _, m_cur = apply_theta(theta_vec.reshape(3, S, 3, P))
            v_cur = np.einsum("tm,madhw->tadhw", C, m_cur).astype(np.float32)
            with torch.no_grad():
                flow_vox = integrate_svf(torch.from_numpy(v_cur) / scale_t, stn, steps=7)
                disp_mm = (flow_vox * scale_t).numpy().astype(np.float64)
            pred_pts = disp_mm[t_arr, :, d_arr, h_arr, w_arr]  # (K_pts, 3)
            res_nav = pred_pts - nav_pts  # (K_pts, 3)

            if robust:
                r_norm = np.linalg.norm(res_nav, axis=1)
                mad = np.median(r_norm) * 1.4826 + 1e-4
                delta = max(0.055, 1.8 * mad) if it >= 3 else max(0.15, 2.2 * mad)
                w_nav = nav_inv_var * np.where(r_norm <= delta, 1.0, (delta / r_norm) ** 2)
            else:
                w_nav = np.full(K_pts, nav_inv_var, dtype=np.float64)

            # Fixed-point Gauss-Newton target:
            # At optimum: H_ov @ theta - g_ov + X_nav^T W_nav (pred_pts(theta) - nav_pts) = 0
            # Linearizing pred_pts(theta + dtheta) ≈ pred_pts(theta) - X_nav @ dtheta:
            # (H_ov + X_nav^T W_nav X_nav) dtheta = -(H_ov @ theta - g_ov) + X_nav^T W_nav (pred_pts - nav_pts)
            Xw = X_nav * w_nav[:, None]
            H_nav = Xw.T @ X_nav
            max_step = 0.0
            for a in range(3):
                grad_ov = H_ov[a] @ theta_vec[a] - g_ov[a]
                rhs = -grad_ov + Xw.T @ res_nav[:, a]
                dtheta = np.linalg.solve(H_ov[a] + H_nav + reg, rhs)
                theta_vec[a] += 0.85 * dtheta
                max_step = max(max_step, float(np.max(np.abs(dtheta))))
            if max_step < 1e-5 and it >= 5:
                break

    # Apply final theta to obtain calibrated slabs (S, T, 3, L, H, W)
    theta_4d = theta_vec.reshape(3, S, 3, P)
    slabs_modes_cal, assembled_modes = apply_theta(theta_4d)

    # Reconstruct calibrated per-state slabs for calibrate(scan) output:
    # cal_slabs[s, t, a] = raw_clean_null[s, t, a] - sum_m C[t, m] * (B_s @ theta[a, s, m])
    cal_slabs = raw_clean_null.copy()
    for s in range(S):
        vlen = valid_lens[s]
        Bs = B_slabs[s]
        for a in range(3):
            drift_modes = np.tensordot(theta_4d[a, s], Bs, axes=([-1], [-1]))  # (3, vlen, H, W)
            drift_t = np.einsum("tm,mhwz->thwz", C, drift_modes)
            cal_slabs[s, :, a, :vlen] -= drift_t
            if vlen < L:
                cal_slabs[s, :, a, vlen:] = 0.0

    return cal_slabs.astype(np.float32), assembled_modes


class ConfigurableDecoder(_ProtectedBase):
    def __init__(
        self,
        *,
        joint_multislab: bool = True,
        robust: bool = True,
        feathered_residual: bool = True,
        nav_mode: str = "exact",
        smoothing: str = "compartment",
        sigma_mm: float = 3.0,
        post_polish: bool = True,
        bypass_merged: bool = False,
        n_poly: int = 10,
    ):
        self.joint_multislab = joint_multislab
        self.robust = robust
        self.feathered_residual = feathered_residual
        self.nav_mode = nav_mode
        self.smoothing = smoothing
        self.sigma_mm = sigma_mm
        self.post_polish = post_polish
        self.bypass_merged = bypass_merged
        self.n_poly = n_poly
        self._cache = {}

    def calibrate(self, scan):
        self._cache["scan"] = scan
        raw = scan["raw"]
        ct = scan["ct"]
        D, H, W = ct.shape
        if self.bypass_merged:
            return np.zeros_like(raw, dtype=np.float32)

        if self.joint_multislab:
            cal_slabs, _ = _solve_joint_multislab(
                raw, scan["code"], scan["nav"], scan["valid"], scan["spacing"], D,
                robust=self.robust,
                feathered=self.feathered_residual,
                nav_mode=self.nav_mode,
                n_poly=self.n_poly,
            )
            return cal_slabs

        # Pairwise sequential chaining (strong-competent baseline that suffers quadratic chain drift!)
        S, T, _, L, _, _ = raw.shape
        K = L // 2
        poly_grid = _poly2_basis_global(D, H, W, n_terms=self.n_poly)
        self._cache["poly_grid"] = poly_grid
        j_ov = np.arange(K, dtype=np.float64)
        var_l = (0.045 + 0.35 * np.exp(-(K - 1.0 - j_ov) / 1.35)) ** 2
        var_r = (0.045 + 0.35 * np.exp(-j_ov / 1.35)) ** 2
        w_ov = 1.0 / (var_l + var_r)
        w_ov /= np.mean(w_ov)
        bw = np.broadcast_to(w_ov[:, None, None], (K, H, W)).ravel()

        cal = np.zeros_like(raw, dtype=np.float64)
        cal[0] = raw[0].astype(np.float64)
        for s in range(S - 1):
            d_ov = (s + 1) * K
            B_ov = poly_grid[d_ov:d_ov + K].reshape(-1, self.n_poly)
            vlen = min(L, D - d_ov)
            B_s1 = poly_grid[d_ov:d_ov + vlen]
            for t in range(T):
                for a in range(3):
                    diff = raw[s + 1, t, a, :K].astype(np.float64) - cal[s, t, a, K:2 * K]
                    beta = _weighted_huber_irls(B_ov, diff.ravel(), bw, robust=self.robust, iters=6)
                    cal[s + 1, t, a, :vlen] = raw[s + 1, t, a, :vlen].astype(np.float64) - np.tensordot(B_s1, beta, axes=([-1], [0]))
        return cal.astype(np.float32)

    def residual(self, canvas):
        if not self.feathered_residual or self.bypass_merged:
            return torch.zeros_like(canvas[:, :3])
        K = canvas.shape[2] // 3
        L = 2 * K
        left_ov = canvas[:, 0:3, K:L]
        right_ov = canvas[:, 3:6, K:L]
        wl, wr = _face_blend_weights(L, K)
        alpha = torch.from_numpy(wr.astype(np.float32)).to(canvas.device).reshape(1, 1, K, 1, 1)
        out = torch.zeros_like(canvas[:, :3])
        out[:, :, K:L] = (alpha - 0.5) * (right_ov - left_ov)
        return out

    def predict(self, merged, ct, lung, code, query, spacing):
        scan = self._cache["scan"]
        D, H, W = ct.shape
        if self.bypass_merged:
            inner = ConfigurableDecoder()
            cal = torch.from_numpy(inner.calibrate(scan))
            S, T, _, L, _, _ = cal.shape
            K = L // 2
            svf_full = torch.empty(T, 3, (S - 1) * K + L, H, W)
            svf_full[:, :, :K] = cal[0, :, :, :K]
            for s in range(S - 1):
                grp = torch.stack([cal[s], cal[s + 1]], dim=1)
                br = torch.zeros(T, 1, L + K, H, W)
                ref = inner._refine_grouped_svf(grp, br, inner.residual, stride=K)
                svf_full[:, :, (s + 1) * K:(s + 2) * K] = ref[:, :, K:L]
            svf_full[:, :, -K:] = cal[-1, :, :, K:]
            return inner.predict(svf_full[:, :, :D].numpy(), ct, lung, code, query, spacing)

        # Robustly project merged (T, 3, D, H, W) onto rank-3 code subspace
        modes = _robust_mode_projection(merged, code, robust=self.robust)

        # If pairwise chaining was used, we still need global navigator polynomial removal
        if not self.joint_multislab:
            modes = self._global_nav_polish(modes, code, scan["nav"], scan["valid"], spacing)

        # Compartment-aware or isotropic spatial denoising
        if self.smoothing == "compartment":
            modes = _compartment_smooth(modes, lung, spacing, sigma_mm=self.sigma_mm)
        elif self.smoothing == "isotropic":
            modes = _isotropic_smooth(modes, spacing, sigma_mm=self.sigma_mm)

        # Final global degree-2 nonlinear polish against navigators (removes any tiny smoothing bias)
        if self.post_polish and self.nav_mode == "exact":
            modes = self._global_nav_polish(modes, code, scan["nav"], scan["valid"], spacing)

        pred = np.einsum("qm,madhw->qadhw", query.astype(np.float64), modes)
        return pred.astype(np.float32)

    def _global_nav_polish(self, modes_init, code, nav, valid, spacing):
        from transform import SpatialTransform, integrate_svf

        T = code.shape[0]
        D, H, W = valid.shape[1:]
        P = self.n_poly
        B_glob = _poly2_basis_global(D, H, W, n_terms=P)
        B_flat = B_glob.reshape(-1, P)

        idx_list = []
        for t in range(T):
            pts = np.argwhere(valid[t] > 0.5)
            for p in pts:
                idx_list.append((t, int(p[0]), int(p[1]), int(p[2])))
        if not idx_list:
            return modes_init
        t_arr = np.array([x[0] for x in idx_list], dtype=np.int64)
        d_arr = np.array([x[1] for x in idx_list], dtype=np.int64)
        h_arr = np.array([x[2] for x in idx_list], dtype=np.int64)
        w_arr = np.array([x[3] for x in idx_list], dtype=np.int64)
        flat_idx = (d_arr * H + h_arr) * W + w_arr

        C = code.astype(np.float64)
        B_pts = B_flat[flat_idx]
        X_lin = (C[t_arr, :, None] * B_pts[:, None, :]).reshape(-1, 3 * P)
        nav_pts = nav[t_arr, :, d_arr, h_arr, w_arr].astype(np.float64)

        theta = np.zeros((3, 3, P), dtype=np.float64)
        stn = SpatialTransform((D, H, W))
        scale_t = torch.from_numpy(spacing.astype(np.float32)).reshape(1, 3, 1, 1, 1)
        reg = 1e-6 * np.eye(3 * P, dtype=np.float64)

        for it in range(8):
            m_cur = modes_init - np.einsum("map,dhwp->madhw", theta, B_glob)
            v_cur = np.einsum("tm,madhw->tadhw", C, m_cur).astype(np.float32)
            with torch.no_grad():
                flow_vox = integrate_svf(torch.from_numpy(v_cur) / scale_t, stn, steps=7)
                disp_mm = (flow_vox * scale_t).numpy().astype(np.float64)
            res = disp_mm[t_arr, :, d_arr, h_arr, w_arr] - nav_pts
            if self.robust:
                r_norm = np.linalg.norm(res, axis=1)
                mad = np.median(r_norm) * 1.4826 + 1e-4
                delta = max(0.055, 1.8 * mad) if it >= 2 else max(0.15, 2.2 * mad)
                rw = np.where(r_norm <= delta, 1.0, (delta / r_norm) ** 2)
            else:
                rw = np.ones(len(idx_list), dtype=np.float64)
            Xw = X_lin * rw[:, None]
            H_mat = Xw.T @ X_lin + reg
            step = 0.0
            for a in range(3):
                db = np.linalg.solve(H_mat, Xw.T @ res[:, a])
                theta[:, a, :] += 0.85 * db.reshape(3, P)
                step = max(step, float(np.max(np.abs(db))))
            if step < 1e-5 and it >= 3:
                break
        return modes_init - np.einsum("map,dhwp->madhw", theta, B_glob)


def make_decoder_class(name: str):
    configs = {
        "ref_full": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="exact", smoothing="compartment", sigma_mm=1.9, post_polish=True,
        ),
        "ctrl_bypass": dict(bypass_merged=True),
        "ctrl_naive_linear": dict(
            joint_multislab=False, robust=False, feathered_residual=False,
            nav_mode="velocity", smoothing="none", post_polish=False,
        ),
        "ctrl_strong_pairwise": dict(
            joint_multislab=False, robust=True, feathered_residual=True,
            nav_mode="exact", smoothing="compartment", sigma_mm=1.9, post_polish=True,
        ),
        "ctrl_strong_vel_nav": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="velocity", smoothing="compartment", sigma_mm=1.9, post_polish=False,
        ),
        "ctrl_strong_bch1": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="bch1", smoothing="compartment", sigma_mm=1.9, post_polish=False,
        ),
        "ctrl_strong_isotropic": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="exact", smoothing="isotropic", sigma_mm=1.9, post_polish=True,
        ),
        "ctrl_strong_no_smooth": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="exact", smoothing="none", post_polish=False,
        ),
        "ctrl_strong_nofeather": dict(
            joint_multislab=True, robust=True, feathered_residual=False,
            nav_mode="exact", smoothing="compartment", sigma_mm=1.9, post_polish=True,
        ),
        "ctrl_strong_ols_nofeather": dict(
            joint_multislab=True, robust=False, feathered_residual=False,
            nav_mode="exact", smoothing="compartment", sigma_mm=1.9, post_polish=True,
        ),
        "ctrl_strong_deg1_drift": dict(
            joint_multislab=True, robust=True, feathered_residual=True,
            nav_mode="exact", smoothing="compartment", sigma_mm=1.9, post_polish=True, n_poly=4,
        ),
    }
    cfg = configs[name]

    class BoundDecoder(ConfigurableDecoder):
        def __init__(self):
            super().__init__(**cfg)

    return BoundDecoder
