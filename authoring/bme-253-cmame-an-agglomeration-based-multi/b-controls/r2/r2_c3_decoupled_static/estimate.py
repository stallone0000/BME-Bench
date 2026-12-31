import numpy as np
import sheet
from scipy.sparse.linalg import splu

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    b = frames.shape[2]
    M, A = sheet.operators(n, rx, ry)
    lu = splu(A.tocsc())
    # Linearized impulse response
    E = np.repeat(np.eye(n * n), 4, axis=0)
    H_list = []
    h = E
    for _ in range(3):
        h = lu.solve(M @ h)
        H_list.append(h.reshape(n * n, 4, n * n).mean(axis=1))
    K0 = sheet.camera(n, blur)
    K = np.vstack([K0 @ H for H in H_list])  # (3*n*n, n*n)

    # Zero-dose nonlinear baseline
    u_cur, w_cur = u.copy(), w.copy()
    base = []
    for _ in range(3):
        w_cur, ion = sheet.reaction(u_cur, w_cur, dt)
        u_cur = lu.solve(M @ (u_cur - 100.0 * dt * ion))
        base.append(K0 @ u_cur.reshape(n * n, 4, b).mean(axis=1))
    base = np.vstack(base).T  # (b, 3*n*n)

    y_idx, x_idx = np.indices((n, n)).reshape(2, -1)
    plane = np.column_stack([np.ones(n * n), (x_idx - (n - 1) / 2) / (n / 2), (y_idx - (n - 1) / 2) / (n / 2)])
    D = np.kron(np.eye(3), plane)
    proj = np.linalg.pinv(D).T

    obs = np.nan_to_num(frames).reshape(-1, b).T
    good = np.isfinite(frames).reshape(-1, b).T.astype(np.float64)
    data = obs - base

    q = np.zeros((b, n * n), dtype=np.float64)
    d = np.zeros((b, 9), dtype=np.float64)
    p, z = q.copy(), d.copy()
    for it in range(60):
        res = (data - p @ K.T - z @ D.T) * good
        clip = noise * (2.5 + 6.0 * np.exp(-it / 8.0))
        res = np.clip(res, -clip, clip)
        qn = np.clip(p + 0.16 * (res @ K - 0.004 * p), 0.0, 0.8)
        dn = z + 0.55 * (res @ proj)
        beta = it / (it + 3.0)
        p = qn + beta * (qn - q)
        z = dn + beta * (dn - d)
        q, d = qn, dn
    return q.T.copy()
