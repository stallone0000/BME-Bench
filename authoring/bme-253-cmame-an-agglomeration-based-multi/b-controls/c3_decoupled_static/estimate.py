"""Control 3: Decoupled static 1-frame linear-diffusion solver (ignores reaction, frames 1-2, outliers)."""
import numpy as np
import scipy.linalg as la
import sheet


def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    N, B = frames.shape[1], frames.shape[2]
    M, A = sheet.operators(n, rx, ry)
    A_cho = la.cho_factor(A.toarray(), lower=True)
    P_step = la.cho_solve(A_cho, M.toarray())
    K = sheet.camera(n, blur)

    E_mat = np.zeros((4 * N, N), dtype=np.float64)
    for i in range(N):
        E_mat[4 * i : 4 * i + 4, i] = 1.0
    C_mat = 0.25 * E_mat.T
    S0 = K @ (C_mat @ (P_step @ E_mat))

    # Static linear baseline (ignores nonlinear ionic reaction!)
    u1_zero = K @ (C_mat @ (P_step @ u))

    yy, xx = np.mgrid[0:n, 0:n]
    xc = ((xx + 0.5) / n - 0.5).ravel()
    yc = ((yy + 0.5) / n - 0.5).ravel()
    X_aff = np.stack([np.ones(N), xc, yc], axis=1)

    # Laplacian smoothness
    idx = np.arange(N).reshape(n, n)
    L = np.zeros((N, N), dtype=np.float64)
    for a, b in list(zip(idx[:, :-1].ravel(), idx[:, 1:].ravel())) + list(zip(idx[:-1, :].ravel(), idx[1:, :].ravel())):
        L[a, a] += 1.0
        L[b, b] += 1.0
        L[a, b] -= 1.0
        L[b, a] -= 1.0

    q_out = np.zeros((N, B), dtype=np.float64)
    valid0 = np.isfinite(frames[0])
    y0 = np.where(valid0, frames[0], 0.0) - u1_zero

    # Single-frame L2 joint solve for (q, affine_0)
    for b in range(B):
        vb = valid0[:, b].astype(np.float64)
        H = np.zeros((N + 3, N + 3), dtype=np.float64)
        rhs = np.zeros(N + 3, dtype=np.float64)
        wS = vb[:, None] * S0
        wX = vb[:, None] * X_aff
        H[:N, :N] = S0.T @ wS + 0.008 * L + 0.002 * np.eye(N)
        H[:N, N:] = S0.T @ wX
        H[N:, :N] = X_aff.T @ wS
        H[N:, N:] = X_aff.T @ wX + 1e-8 * np.eye(3)
        rhs[:N] = S0.T @ (vb * y0[:, b])
        rhs[N:] = X_aff.T @ (vb * y0[:, b])
        sol = la.solve(H, rhs, assume_a="pos")
        q_out[:, b] = np.clip(sol[:N], 0.0, 0.8)

    return q_out.astype(np.float64)
