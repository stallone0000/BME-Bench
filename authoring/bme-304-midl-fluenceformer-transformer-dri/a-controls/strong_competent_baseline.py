import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, cg
from scipy import sparse


def align_pred_to_gt(pred_9hw, gt_9hw):
    # Estimate a separate affine gain plane for every possible association.
    B, H, W = gt_9hw.shape
    z, u = np.mgrid[-1 : 1 : complex(H), -1 : 1 : complex(W)]
    P = np.stack([np.ones_like(u), u, z], axis=-1).reshape(-1, 3)
    alt = np.concatenate([pred_9hw, pred_9hw[:, :, ::-1]])
    ok = np.isfinite(alt).reshape(2 * B, -1)
    d = np.nan_to_num(alt).reshape(2 * B, -1)
    X = d[:, :, None] * P
    y = gt_9hw.reshape(B, -1)
    coef = np.linalg.solve(
        X.swapaxes(1, 2) @ X + 0.15 * np.eye(3), X.swapaxes(1, 2) @ y.T
    )
    adj = (X @ coef).transpose(2, 0, 1)
    r = (adj - y[:, None, :]) * ok
    cost = np.sum(np.minimum(r**2, 0.25**2), axis=-1) / np.maximum(1, (ok @ y.T**2).T)
    _, mapping = linear_sum_assignment(np.minimum(cost[:, :B], cost[:, B:]))
    a = np.arange(B)
    mapping += B * (cost[a, mapping + B] < cost[a, mapping])
    result = np.where(ok[mapping], adj[a, mapping], np.nan)
    return result.reshape(B, H, W), mapping


def regularizer(shape):
    I = sparse.eye(np.prod(shape), format="csr")
    grid = np.arange(I.shape[0]).reshape(shape)
    L = 0
    for axis in [1, 2]:
        idx = np.moveaxis(grid, axis, 0)
        D = I[idx[2:].ravel()] + I[idx[:-2].ravel()] - 2 * I[idx[1:-1].ravel()]
        L = L + D.T @ D
    return L.tocsr()


def recover(A, dose, valid, ptv, organ, angles, nominal, drafts, aperture):
    shape = nominal.shape
    y = dose[valid]
    M = A[valid.ravel()]
    MT = M.T.tocsr()
    L = regularizer(shape)
    x = nominal.ravel()
    for k in range(7):
        w = np.minimum(1, 0.024 / (abs(M @ x - y) + 1e-10)) if k else np.ones_like(y)
        if k >= 3:
            d, _ = align_pred_to_gt(drafts, x.reshape(shape))
            ok = np.isfinite(d.ravel())
            d = np.nan_to_num(d).ravel()
            std = np.sqrt(0.024**2 + (0.104 * x) ** 2)
            wd = ok * (0.014 / std) ** 2 * np.minimum(1, 2 * std / (abs(x - d) + 1e-9))
        else:
            wd = d = 0.0
        wn = (0.014 / (0.02 + 0.20 * aperture.ravel() + 0.08 * nominal.ravel())) ** 2

        def apply(t):
            return MT @ (w * (M @ t)) + 0.0016 * (L @ t) + (wn + wd) * t

        rhs = MT @ (w * y) + wn * nominal.ravel() + wd * d
        x = cg(
            LinearOperator((x.size, x.size), matvec=apply),
            rhs,
            x0=x,
            rtol=1e-6,
            maxiter=60,
        )[0].clip(0, 4)
    return x.reshape(shape) / (A @ x)[ptv.ravel()].mean()
