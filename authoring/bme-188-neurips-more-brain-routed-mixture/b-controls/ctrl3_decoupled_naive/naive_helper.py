import numpy as np
import scipy.linalg as la

def unit_prfs(xy, sigma, gaze):
    pts = np.linspace(-3.5, 3.5, 8, dtype=np.float64)
    xx, yy = np.meshgrid(pts, pts)
    gx, gy = xx.ravel(), yy.ravel()
    cx = xy[None, :, 0] + gaze[:, None, 0]
    cy = xy[None, :, 1] + gaze[:, None, 1]
    dx = gx[None, None, :] - cx[:, :, None]
    dy = gy[None, None, :] - cy[:, :, None]
    raw = np.exp(-(dx * dx + dy * dy) / (2.0 * (sigma[None, :, None] ** 2)))
    return raw / raw.sum(axis=-1, keepdims=True)

def calibrate_ols(loc):
    xy, sigma, group = loc["xy"], loc["sigma"], loc["group"]
    gaze, known = loc["gaze"], loc["known"]
    run = loc["runs"][0]
    y, h, z, keep = run["y"], run["h"], run["z"], run["keep"]
    slot, look, options = run["slot"], run["look"], run["options"]
    V = len(sigma)
    U = unit_prfs(xy, sigma, gaze)
    g_idx = options[0, look]
    a0 = (U[g_idx] @ known[slot, :64, None])[:, :, 0]
    a1 = (U[g_idx] @ known[slot, 64:, None])[:, :, 0]
    T = y.shape[0]
    D0 = np.zeros((T, V)); D1 = np.zeros((T, V))
    for g in range(h.shape[0]):
        vg = group == g
        D0[:, vg] = h[g] @ a0[:, vg]
        D1[:, vg] = h[g] @ a1[:, vg]
    yk, d0k, d1k, zk = y[keep], D0[keep], D1[keep], z[keep]
    Qz, _ = la.qr(zk, mode="economic")
    yp = yk - Qz @ (Qz.T @ yk)
    d0p = d0k - Qz @ (Qz.T @ d0k)
    d1p = d1k - Qz @ (Qz.T @ d1k)
    s00 = np.sum(d0p * d0p, axis=0) + 1e-6
    s01 = np.sum(d0p * d1p, axis=0)
    s11 = np.sum(d1p * d1p, axis=0) + 1e-6
    b0 = np.sum(d0p * yp, axis=0)
    b1 = np.sum(d1p * yp, axis=0)
    det = s00 * s11 - s01 * s01
    W = np.stack([(s11 * b0 - s01 * b1) / det, (s00 * b1 - s01 * b0) / det], axis=-1)
    return np.ascontiguousarray(np.clip(W, -1.99, 1.99), dtype=np.float64)

def recover_naive(scan, maps):
    group = scan["group"]
    runs = scan["runs"]
    R, V = len(runs), len(group)
    N = runs[0]["slot"].shape[0]
    B = int(runs[0]["epoch"].max()) + 1
    O = np.zeros((R, B), dtype=np.int64)
    # Decoupled per-event deconvolution ignoring O shifts, modes, rho, faults, and cov
    betas = np.zeros((R, N, V), dtype=np.float64)
    g_idxs = []
    for r, run in enumerate(runs):
        keep = run["keep"]
        yk, zk, hk = run["y"][keep], run["z"][keep], run["h"][:, keep, :]
        Qz, _ = la.qr(zk, mode="economic")
        yp = yk - Qz @ (Qz.T @ yk)
        inv_slot = np.argsort(run["slot"])
        g_idxs.append(run["options"][0, run["look"]][inv_slot])
        for g in range(hk.shape[0]):
            vg = group == g
            Hp = hk[g][:, inv_slot] - Qz @ (Qz.T @ hk[g][:, inv_slot])
            betas[r][:, vg] = la.solve(Hp.T @ Hp + 0.1 * np.eye(N), Hp.T @ yp[:, vg], assume_a="pos")
    X = np.zeros((N, 128), dtype=np.float64)
    for n in range(N):
        A = np.zeros((128, 128), dtype=np.float64)
        rhs = np.zeros(128, dtype=np.float64)
        for r in range(R):
            Mr = maps[g_idxs[r][n]]
            A += Mr.T @ Mr
            rhs += Mr.T @ betas[r, n]
        X[n] = la.solve(A + 1.0 * np.eye(128), rhs, assume_a="pos")
    return np.ascontiguousarray(O, dtype=np.int64), np.ascontiguousarray(np.clip(X, -7.9, 7.9), dtype=np.float64)
