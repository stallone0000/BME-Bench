"""Control 3b (Decoupled): Robust RANSAC + Thin-Plate Spline using ONLY sparse marks (ignoring tags)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fit_ransac_affine(pts, disp):
    K = len(pts)
    X = np.column_stack([pts[:, 0] - 47.5, pts[:, 1] - 47.5, np.ones(K)])
    best_inliers = None
    best_cnt = -1
    best_err = 1e18
    rng = np.random.default_rng(0)
    for _ in range(300):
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
            best_inliers = inl
    if best_inliers is None or best_inliers.sum() < 4:
        best_inliers = np.ones(K, dtype=bool)
    W, *_ = np.linalg.lstsq(X[best_inliers], disp[best_inliers], rcond=None)
    return W, best_inliers


def _fit_tps(pts, disp, lam=15.0):
    N = len(pts)
    dx = pts[:, 0:1] - pts[:, 0:1].T
    dy = pts[:, 1:2] - pts[:, 1:2].T
    r2 = dx * dx + dy * dy
    Kmat = np.where(r2 > 0, r2 * np.log(np.maximum(r2, 1e-12)), 0.0)
    P = np.column_stack([np.ones(N), pts[:, 0], pts[:, 1]])
    L = np.zeros((N + 3, N + 3), dtype=np.float64)
    L[:N, :N] = Kmat + lam * np.eye(N)
    L[:N, N:] = P
    L[N:, :N] = P.T
    rhs = np.zeros((N + 3, 2), dtype=np.float64)
    rhs[:N] = disp
    sol = np.linalg.solve(L, rhs)
    w, a = sol[:N], sol[N:]

    yy, xx = np.mgrid[:96, :96].astype(np.float64)
    gx = xx.ravel()
    gy = yy.ravel()
    rx = gx[:, None] - pts[None, :, 0]
    ry = gy[:, None] - pts[None, :, 1]
    gr2 = rx * rx + ry * ry
    gK = np.where(gr2 > 0, gr2 * np.log(np.maximum(gr2, 1e-12)), 0.0)
    u = gK @ w + a[0] + gx[:, None] * a[1] + gy[:, None] * a[2]
    return u.reshape(96, 96, 2)


class FeatureBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, scan):
        marks = scan["marks"].astype(np.float64)
        pts = marks[:, :2]
        disp = marks[:, 2:] - marks[:, :2]
        _, inl = _fit_ransac_affine(pts, disp)
        u_hat = _fit_tps(pts[inl], disp[inl], lam=25.0).astype(np.float32)

        yy, xx = np.mgrid[:96, :96].astype(np.float32)
        scale = 1.1
        mov = np.stack([(xx - 47.5) * scale, (yy - 47.5) * scale], axis=0)
        fix = np.stack([(xx + u_hat[..., 0] - 47.5) * scale, (yy + u_hat[..., 1] - 47.5) * scale], axis=0)
        fine = torch.from_numpy(np.stack([fix, mov], axis=0))
        coarse = F.avg_pool2d(fine, 2)
        return [coarse, fine]
