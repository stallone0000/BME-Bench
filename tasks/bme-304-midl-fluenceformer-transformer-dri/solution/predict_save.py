# Modified beam alignment and joint reconstruction. SPDX-License-Identifier: Apache-2.0
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, cg
from scipy import sparse


def basis(shape):
    B, H, W = shape
    z, u = np.mgrid[-1 : 1 : complex(H), -1 : 1 : complex(W)]
    return np.stack([np.ones_like(u), u, z], axis=-1).reshape(-1, 3)


def align_pred_to_gt(pred_9hw, gt_9hw):
    B = gt_9hw.shape[0]
    P = basis(gt_9hw.shape)
    alt = np.concatenate([pred_9hw, pred_9hw[:, :, ::-1]])
    d = np.nan_to_num(alt).reshape(2 * B, -1)
    y = gt_9hw.reshape(B, -1)
    w = (y[:, None, :] > 0.12) * np.isfinite(alt).reshape(2 * B, -1)
    log = np.log(y[:, None, :] + 0.01) - np.log(d + 0.01)
    r = log
    for i in range(4):
        W = w / (1 + (r / (0.45 if i == 0 else 0.18)) ** 2)
        L = P.T * W[:, :, None, :]
        c = np.linalg.solve(L @ P + 0.21 * np.eye(3), L @ log[..., None])
        r = log - (P @ c)[..., 0]
    cost = (np.minimum(r * r, 0.18) * w).sum(2) / w.sum(2).clip(min=1)
    cost += 0.001 * (c**2).sum((2, 3))
    _, mapping = linear_sum_assignment(np.minimum(cost[:, :B], cost[:, B:]))
    a = np.arange(B)
    mapping += B * (cost[a, mapping + B] < cost[a, mapping])
    return alt[mapping], c[a, mapping]


def curvature(shape, support):
    grid = np.arange(np.prod(shape)).reshape(shape)
    I = sparse.eye(grid.size, format="csr")
    L = 0
    for axis in [1, 2]:
        idx = np.moveaxis(grid, axis, 0)
        D = I[idx[2:].ravel()] + I[idx[:-2].ravel()] - 2 * I[idx[1:-1].ravel()]
        a = support[idx[1:-1].ravel()]
        L = L + D.T @ sparse.diags(a / (a + 0.09)) @ D
    S = sparse.diags(1 / (0.018 + support))
    return (S @ L @ S).tocsr()


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    shape = nominal.shape
    y = dose[valid]
    M = A[valid.ravel()]
    MT = M.T.tocsr()
    support = aperture.ravel()
    L = curvature(shape, support)
    n = np.minimum(nominal.ravel(), 1.35 * support)
    x = n.copy()
    P = basis(shape)
    B = len(angles)
    for k in range(10):
        residual = M @ x - y
        scale = 0.044 if k < 3 else 0.021
        w = 1 / (1 + (residual / scale) ** 4 * 0.10) if k else np.ones_like(y)
        wn = (0.014 / (0.0016 + 0.22 * support + 0.09 * n)) ** 2
        if k >= 3:
            # Marginalize calibration in each weighted local quadratic.
            if k in (3, 5, 7):
                d, c = align_pred_to_gt(drafts, x.reshape(shape))
                ok = np.isfinite(d.ravel())
                raw = np.nan_to_num(d).ravel()
            d = raw * np.exp((P @ c).ravel())
            std = np.sqrt(0.019**2 + (0.098 * x) ** 2)
            wd = ok * (0.014 / std) ** 2 / (1 + ((x - d) / std / 3) ** 4)
            J = P * x.reshape(B, -1, 1)
            JT = J.transpose(0, 2, 1) * wd.reshape(B, 1, -1)
            prior = np.diag([0.016, 0.027, 0.027])
            K = np.linalg.inv(JT @ J + prior)

            def reduce(t):
                return (J @ (K @ (JT @ t.reshape(B, -1, 1)))).ravel()

            offset = wd * (d - reduce(d) - (J @ (K @ prior @ c)).ravel())
        else:
            wd = offset = 0.0
            reduce = lambda t: 0.0
        lam = 0.0013

        def apply(t):
            return MT @ (w * (M @ t)) + lam * (L @ t) + (wn + wd) * t - wd * reduce(t)

        rhs = MT @ (w * y) + wn * n + offset
        diag = MT @ w * 0.085 + lam * L.diagonal() + wn + wd
        size = (x.size, x.size)
        x = cg(
            LinearOperator(size, matvec=apply),
            rhs,
            x0=x,
            rtol=1e-6,
            maxiter=85,
            M=LinearOperator(size, matvec=lambda r: r / diag),
        )[0].clip(0, 4)
        if k >= 3:
            c += K @ (JT @ (x - d).reshape(B, -1, 1) - prior @ c)
    x = np.minimum(x, 2.5 * support)
    return x.reshape(shape) / (A @ x)[ptv.ravel()].mean()
