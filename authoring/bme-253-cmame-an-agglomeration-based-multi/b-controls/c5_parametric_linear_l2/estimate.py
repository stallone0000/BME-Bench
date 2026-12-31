"""Control 5: Strong parametric multi-spot baseline using linearized diffusion + L2 loss.

Exploits `sites` elliptical Gaussian structure and joint per-frame affine drift
removal, but uses linearized diffusion without nonlinear ionic reaction defect
correction and standard L2 loss without robust transient-spike suppression.
"""
import numpy as np
from scipy.sparse.linalg import splu
import sheet


def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    N, B = frames.shape[1], frames.shape[2]
    M, A = sheet.operators(n, rx, ry)
    lu = splu(A.tocsc())
    h = sheet.camera(n, blur)
    y, x = np.indices((n, n)).reshape(2, -1)
    xy = np.stack([x, y], axis=1).astype(np.float64)
    plane = np.column_stack([np.ones(N), (xy - (n - 1) / 2.0) / (n / 2.0)])
    D = np.kron(np.eye(3), plane)
    proj = np.linalg.pinv(D)

    mask = np.isfinite(frames)
    obs = np.nan_to_num(frames)
    # Linearized zero-dose diffusion baseline (ignores nonlinear ionic current)
    u_cur = u.copy()
    zero_frames = []
    for _ in range(3):
        u_cur = lu.solve(M @ u_cur)
        zero_frames.append(h @ u_cur.reshape(N, 4, B).mean(axis=1))
    zero = np.stack(zero_frames)

    resp = np.repeat(np.eye(N), 4, axis=0)
    kernels = []
    for _ in range(3):
        resp = lu.solve(M @ resp)
        kernels.append(h @ resp.reshape(N, 4, -1).mean(axis=1))
    H = np.vstack(kernels)

    data = (obs - zero).reshape(3 * N, B)
    good = mask.reshape(3 * N, B).astype(np.float64)

    # Stage 1: Linearized L2 sparse FISTA initialization
    q = np.zeros((N, B), dtype=np.float64)
    d = np.zeros((9, B), dtype=np.float64)
    p_v, b_v = q, d
    L = np.diff(np.eye(n), 2, axis=0)
    Q = np.kron(np.eye(n), L.T @ L) + np.kron(L.T @ L, np.eye(n))
    for i in range(60):
        e = (data - H @ p_v - D @ b_v) * good
        new_q = np.clip(p_v + 0.28 * (H.T @ e - noise * 0.4 - 0.003 * (Q @ p_v)), 0.0, 0.8)
        new_d = b_v + 0.60 * (proj @ e)
        th = i / (i + 3.0)
        p_v, b_v = new_q + th * (new_q - q), new_d + th * (new_d - d)
        q, d = new_q, new_d

    # Stage 2: Greedy peak extraction for `sites` elliptical Gaussians
    pts = []
    rem = q.T.copy()
    for _ in range(sites):
        center = xy[rem.argmax(axis=1)]
        rr = ((xy - center[:, None]) ** 2).sum(-1)
        wt = rem * np.exp(-0.5 * rr)
        ref = wt @ xy / np.maximum(1e-12, wt.sum(-1, keepdims=True))
        amp = np.clip(1.4 * rem.max(axis=1), 0.3, 0.68)
        pts.append(np.column_stack([ref, amp, np.ones_like(amp) * 0.95, np.ones_like(amp) * 0.95, amp * 0.0]))
        rem[rr < 8.0] = 0.0
    p = np.stack(pts, axis=1)

    def kernels_fn(params):
        px, py, pa, pr, ps, pt = np.moveaxis(params[..., None], 2, 0)
        vv = (xy[:, 0] - px) / pr
        zz = (xy[:, 1] - py) / ps
        uu = (vv - pt * zz) / (1.0 - pt * pt)
        ww = (zz - pt * vv) / (1.0 - pt * pt)
        g = np.exp(-0.5 * (vv * uu + zz * ww))
        f = pa * g
        jac = np.stack([f * uu / pr, f * ww / ps, g, f * uu * vv / pr, f * ww * zz / ps, f * uu * ww], axis=2)
        return f.sum(1).T, jac.reshape(len(params), -1, N)

    dim = 6 * sites
    prior = np.array([0.0, 0.0, 0.49, 0.95, 0.95, 0.0])
    reg = (noise * np.tile([0.0, 0.0, 6.0, 5.0, 5.0, 4.0], sites)) ** 2
    good_T = good.T
    HT = H.T.copy()

    # Standard L2 Gauss-Newton (no robust outlier downweighting, no nonlinear reaction correction)
    for it in range(10):
        q_cur, jac = kernels_fn(p)
        e = (data - H @ q_cur - D @ d).T
        J = np.empty((B, dim + 9, HT.shape[1]), dtype=np.float64)
        J[:, :dim] = (jac.reshape(-1, N) @ HT).reshape(B, dim, -1)
        J[:, dim:] = D.T
        wt = J * good_T[:, None, :]
        G = wt @ J.transpose(0, 2, 1)
        rhs = (wt @ e[..., None])[..., 0]
        diag = np.arange(dim)
        G[:, diag, diag] += reg + 0.0005 + (0.05 if it < 4 else 0.005) * G[:, diag, diag]
        rhs[:, :dim] -= reg * (p - prior).reshape(B, -1)
        G[:, dim:, dim:] += np.eye(9) * 0.07
        delta = np.linalg.solve(G, rhs[..., None])[..., 0]
        p += np.clip(delta[:, :dim].reshape(p.shape), -0.35, 0.35)
        p = np.clip(p, [-0.2, -0.2, 0.22, 0.55, 0.55, -0.68], [n - 0.8, n - 0.8, 0.76, 1.85, 1.85, 0.68])
        d += delta[:, dim:].T

    return np.clip(kernels_fn(p)[0], 0.0, 0.8).astype(np.float64)
