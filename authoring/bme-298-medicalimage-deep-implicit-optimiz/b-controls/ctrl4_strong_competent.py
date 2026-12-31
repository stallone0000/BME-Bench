"""Control 4 (Strong Competent Baseline - truly strong, bug-free classical HARP + biharmonic):
- Demodulates moving reference scan to recover smooth b_x(z), b_y(z)
- Fits RANSAC affine model to sparse marks (rejecting up to 1/3 gross outliers)
- Initializes displacement with RANSAC affine (and weak TPS residual)
- Iteratively unwraps fixed tag phases against moving phase using demodulated complex smoothing
  and full 2x2 phase Jacobian (including grad b)
- Solves biharmonic (L^2 bending energy, zero affine shrinkage!) on residual u - u_aff
  with classical amplitude-squared weights |S_fix|^2 inside mask + inlier mark anchors
- Encodes optimal linear coordinate features for solver.diffeo.register.

What it deliberately does NOT have (standard classical HARP limitation):
- Uses amplitude-only weighting |S_fix|^2 without robust phase-consistency / interference rejection
  (so superposed tissue tags inside dropout W or overlapping M still pull the fit)
- Uses single-pass affine RANSAC initialization without spatial phase-unwrapping graph / multi-hypothesis
  disambiguation for large non-affine phase jumps.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def _fit_ransac_affine(pts, disp):
    K = len(pts)
    X = np.column_stack([pts[:, 0] - 47.5, pts[:, 1] - 47.5, np.ones(K)])
    best_inl = None
    best_cnt = -1
    best_err = 1e18
    rng = np.random.default_rng(0)
    for _ in range(500):
        idx = rng.choice(K, size=3, replace=False)
        A = X[idx]
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        W = np.linalg.solve(A, disp[idx])
        pred = X @ W
        err = np.linalg.norm(pred - disp, axis=1)
        inl = err < 2.2
        cnt = int(inl.sum())
        se = float(err[inl].sum()) if cnt > 0 else 1e18
        if cnt > best_cnt or (cnt == best_cnt and se < best_err):
            best_cnt = cnt
            best_err = se
            best_inl = inl
    if best_inl is None or best_inl.sum() < 4:
        best_inl = np.ones(K, dtype=bool)
    W, *_ = np.linalg.lstsq(X[best_inl], disp[best_inl], rcond=None)
    return W, best_inl


def _build_biharmonic(H=96, W=96):
    # Thin-plate bending energy Dxx^2 + 2*Dxy^2 + Dyy^2 (nullspace = exact affine functions!)
    N = H * W
    idx = np.arange(N).reshape(H, W)

    def build_op(entries):
        rows, cols, vals = [], [], []
        r_idx = 0
        for y in range(H):
            for x in range(W):
                ok = True
                for dy, dx, _ in entries:
                    if not (0 <= y + dy < H and 0 <= x + dx < W):
                        ok = False
                        break
                if not ok:
                    continue
                for dy, dx, v in entries:
                    rows.append(r_idx)
                    cols.append(idx[y + dy, x + dx])
                    vals.append(v)
                r_idx += 1
        return coo_matrix((vals, (rows, cols)), shape=(r_idx, N)).tocsc()

    Dxx = build_op([(0, -1, 1.0), (0, 0, -2.0), (0, 1, 1.0)])
    Dyy = build_op([(-1, 0, 1.0), (0, 0, -2.0), (1, 0, 1.0)])
    Dxy = build_op([(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)])
    B = (Dxx.T @ Dxx) + (Dyy.T @ Dyy) + 2.0 * (Dxy.T @ Dxy)
    return B.tocsc()


_BIHARM_96 = None


def _get_biharm96():
    global _BIHARM_96
    if _BIHARM_96 is None:
        _BIHARM_96 = _build_biharmonic(96, 96)
    return _BIHARM_96


class FeatureBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, scan):
        mask = scan["mask"].astype(bool)
        tags = scan["tags"].astype(np.float64)
        pitch = scan["pitch"].astype(np.float64)
        marks = scan["marks"].astype(np.float64)

        yy, xx = np.mgrid[:96, :96].astype(np.float64)

        # 1. Estimate smooth moving phase offset b_x, b_y by demodulating reference scan
        mov_c = [
            tags[1, ..., 0] + 1j * tags[1, ..., 1],
            tags[1, ..., 2] + 1j * tags[1, ..., 3],
        ]
        b_cos, b_sin = [], []
        for axis, z in enumerate([xx, yy]):
            carrier = np.exp(-1j * (2.0 * np.pi / pitch[axis]) * z)
            demod = mov_c[axis] * carrier
            dr = gaussian_filter(demod.real, sigma=3.5, mode="nearest")
            di = gaussian_filter(demod.imag, sigma=3.5, mode="nearest")
            mag = np.hypot(dr, di) + 1e-12
            b_cos.append(dr / mag)
            b_sin.append(di / mag)

        def eval_mov_phase(qx, qy, axis):
            c = map_coordinates(b_cos[axis], [qy, qx], order=1, mode="nearest")
            s = map_coordinates(b_sin[axis], [qy, qx], order=1, mode="nearest")
            z = qx if axis == 0 else qy
            return (2.0 * np.pi / pitch[axis]) * z + np.arctan2(s, c)

        # 2. RANSAC affine fit on sparse marks
        pts = marks[:, :2]
        disp = marks[:, 2:] - marks[:, :2]
        W_aff, inl = _fit_ransac_affine(pts, disp)
        ux = (xx - 47.5) * W_aff[0, 0] + (yy - 47.5) * W_aff[1, 0] + W_aff[2, 0]
        uy = (xx - 47.5) * W_aff[0, 1] + (yy - 47.5) * W_aff[1, 1] + W_aff[2, 1]

        fix_c = [
            tags[0, ..., 0] + 1j * tags[0, ..., 1],
            tags[0, ..., 2] + 1j * tags[0, ..., 3],
        ]

        # Standard classical HARP amplitude-squared weights
        amp_x = np.abs(fix_c[0])
        amp_y = np.abs(fix_c[1])
        w_x = np.where(mask, np.clip(amp_x ** 2, 0.0, 1.5), 0.0)
        w_y = np.where(mask, np.clip(amp_y ** 2, 0.0, 1.5), 0.0)

        w_m = np.zeros((96, 96), dtype=np.float64)
        mx_val = np.zeros((96, 96), dtype=np.float64)
        my_val = np.zeros((96, 96), dtype=np.float64)
        for k in np.where(inl)[0]:
            px, py = int(round(pts[k, 0])), int(round(pts[k, 1]))
            w_m[py, px] = 2.0
            mx_val[py, px] = disp[k, 0]
            my_val[py, px] = disp[k, 1]

        B = _get_biharm96()

        # 3. Iterative HARP phase-residual unwrapping + exact thin-plate bending energy
        for it in range(5):
            qx = xx + ux
            qy = yy + uy
            th_pred_x = eval_mov_phase(qx, qy, 0)
            th_pred_y = eval_mov_phase(qx, qy, 1)

            res_x = fix_c[0] * np.exp(-1j * th_pred_x)
            res_y = fix_c[1] * np.exp(-1j * th_pred_y)
            dth_x = np.angle(res_x)
            dth_y = np.angle(res_y)

            obs_ux = ux + (pitch[0] / (2.0 * np.pi)) * dth_x
            obs_uy = uy + (pitch[1] / (2.0 * np.pi)) * dth_y

            lam = 60.0 if it < 2 else 15.0
            A_x = diags((w_x + w_m).ravel()) + lam * B
            A_y = diags((w_y + w_m).ravel()) + lam * B
            rhs_x = (w_x * obs_ux + w_m * mx_val).ravel()
            rhs_y = (w_y * obs_uy + w_m * my_val).ravel()
            ux = spsolve(A_x, rhs_x).reshape(96, 96)
            uy = spsolve(A_y, rhs_y).reshape(96, 96)

        u_hat = np.stack([ux, uy], axis=-1).astype(np.float32)
        scale = 1.15
        xx32 = xx.astype(np.float32)
        yy32 = yy.astype(np.float32)
        mov = np.stack([(xx32 - 47.5) * scale, (yy32 - 47.5) * scale], axis=0)
        fix = np.stack(
            [(xx32 + u_hat[..., 0] - 47.5) * scale, (yy32 + u_hat[..., 1] - 47.5) * scale],
            axis=0,
        )
        fine = torch.from_numpy(np.stack([fix, mov], axis=0))
        coarse = F.avg_pool2d(fine, 2)
        return [coarse, fine]
