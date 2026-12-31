# Control 5: Very strong competent baseline with Huber-TV + exact Schur-complement offsets
# + sample-wise Huber IRLS + simplex ADMM, but WITHOUT discrete whole-cycle phase unwrapping
# and WITHOUT coherent path-level multipath echo rejection.
from scipy.linalg import cho_factor, cho_solve


def _proj_simplex_2(U):
    U = np.maximum(U, 0.0)
    s = U[:, 0] + U[:, 1]
    over = s > 1.0
    if np.any(over):
        d = (s[over] - 1.0) * 0.5
        u0 = U[over, 0] - d
        u1 = U[over, 1] - d
        n0 = u0 < 0.0
        n1 = u1 < 0.0
        U[over, 0] = np.where(n0, 0.0, np.where(n1, 1.0, u0))
        U[over, 1] = np.where(n0, 1.0, np.where(n1, 0.0, u1))
    return U


def _offset_basis(V, D):
    M = np.zeros((V * D, V + D - 1), dtype=np.float64)
    for v in range(V):
        M[v * D : (v + 1) * D, v] = 1.0
    for d in range(D - 1):
        M[d::D, V + d] = 1.0
    return M


def _huber_tv_matrix(U, N, eps=0.018):
    K = N * N
    U3 = U.reshape(N, N, 2)
    dx = U3[:, 1:, :] - U3[:, :-1, :]
    dy = U3[1:, :, :] - U3[:-1, :, :]
    wx = 1.0 / np.sqrt(dx * dx + eps * eps)
    wy = 1.0 / np.sqrt(dy * dy + eps * eps)
    Q = np.zeros((2 * K, 2 * K), dtype=np.float64)
    idx = np.arange(K).reshape(N, N)
    a_h, b_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    a_v, b_v = idx[:-1, :].ravel(), idx[1:, :].ravel()
    for m in range(2):
        off = m * K
        wh = wx[:, :, m].ravel()
        wv = wy[:, :, m].ravel()
        ah, bh = a_h + off, b_h + off
        av, bv = a_v + off, b_v + off
        np.add.at(Q, (ah, ah), wh); np.add.at(Q, (bh, bh), wh)
        np.add.at(Q, (ah, bh), -wh); np.add.at(Q, (bh, ah), -wh)
        np.add.at(Q, (av, av), wv); np.add.at(Q, (bv, bv), wv)
        np.add.at(Q, (av, bv), -wv); np.add.at(Q, (bv, av), -wv)
    return Q


def _schur_normal_eqs(L2, dS, y, w, xi, M):
    R, K = L2.shape
    F = len(xi)
    P = M.shape[1]
    w_l = w[:, :, :, 0].reshape(R, F)
    w_d = w[:, :, :, 1].reshape(R, F)
    y_l = y[:, :, :, 0].reshape(R, F)
    y_d = y[:, :, :, 1].reshape(R, F)

    S0 = w_l.sum(axis=1)
    S1 = (w_l * xi[None, :]).sum(axis=1)
    S2 = (w_l * (xi[None, :] ** 2)).sum(axis=1)
    R0 = (w_l * y_l).sum(axis=1)
    R1 = (w_l * y_l * xi[None, :]).sum(axis=1)
    H_ol = np.block([
        [(M.T * S0) @ M, (M.T * S1) @ M],
        [(M.T * S1) @ M, (M.T * S2) @ M],
    ]) + 1e-8 * np.eye(2 * P)
    rhs_ol = np.concatenate([M.T @ R0, M.T @ R1])

    dSl = dS[:, :, 0]
    C0 = (w_l[:, None, :] * dSl[None, :, :]).sum(axis=2)
    C1 = (w_l[:, None, :] * dSl[None, :, :] * xi[None, None, :]).sum(axis=2)
    B_l = np.zeros((2 * P, 2 * K), dtype=np.float64)
    for m in range(2):
        B_l[:P, m * K : (m + 1) * K] = (M.T * C0[:, m]) @ L2
        B_l[P:, m * K : (m + 1) * K] = (M.T * C1[:, m]) @ L2

    Sd0 = w_d.sum(axis=1)
    Rd0 = (w_d * y_d).sum(axis=1)
    H_od = (M.T * Sd0) @ M + 1e-8 * np.eye(P)
    rhs_od = M.T @ Rd0
    dSd = dS[:, :, 1]
    Cd0 = (w_d[:, None, :] * dSd[None, :, :]).sum(axis=2)
    B_d = np.zeros((P, 2 * K), dtype=np.float64)
    for m in range(2):
        B_d[:, m * K : (m + 1) * K] = (M.T * Cd0[:, m]) @ L2

    w_flat = w.reshape(R, F, 2)
    y_flat = y.reshape(R, F, 2)
    G = np.einsum("rfc,mfc,nfc->rmn", w_flat, dS, dS)
    b = np.einsum("rfc,rfc,mfc->rm", w_flat, y_flat, dS)
    H_uu = np.zeros((2 * K, 2 * K), dtype=np.float64)
    H_uu[:K, :K] = (L2.T * G[:, 0, 0]) @ L2
    H_uu[K:, K:] = (L2.T * G[:, 1, 1]) @ L2
    H01 = (L2.T * G[:, 0, 1]) @ L2
    H_uu[:K, K:] = H01
    H_uu[K:, :K] = H01.T
    rhs_u = np.concatenate([L2.T @ b[:, 0], L2.T @ b[:, 1]])

    cf_l = cho_factor(H_ol)
    cf_d = cho_factor(H_od)
    H_eff = H_uu - B_l.T @ cho_solve(cf_l, B_l) - B_d.T @ cho_solve(cf_d, B_d)
    H_eff = 0.5 * (H_eff + H_eff.T)
    rhs_eff = rhs_u - B_l.T @ cho_solve(cf_l, rhs_ol) - B_d.T @ cho_solve(cf_d, rhs_od)
    return H_eff, rhs_eff, (cf_l, rhs_ol, B_l, cf_d, rhs_od, B_d)


def _solve_admm(H, rhs, K, u_init, n_iter=45):
    diag_med = float(np.median(np.diag(H)))
    rho = max(diag_med * 0.25, 1.0)
    cf = cho_factor(H + rho * np.eye(2 * K))
    z = u_init.copy()
    dual = np.zeros_like(z)
    for _ in range(n_iter):
        v = rhs + rho * np.concatenate([z[:, 0] - dual[:, 0], z[:, 1] - dual[:, 1]])
        u_vec = cho_solve(cf, v)
        u = np.column_stack([u_vec[:K], u_vec[K:]])
        z_new = _proj_simplex_2(u + dual)
        dual += u - z_new
        z = z_new
    return z


def invert(spectra, hertz, lengths, data, sigma):
    V, D, K = lengths.shape
    N = int(round(np.sqrt(K)))
    F = len(hertz)
    xi = np.linspace(-1.0, 1.0, F)
    dS = spectra[1:] - spectra[0:1]
    L_tot = lengths.sum(axis=-1)
    y0 = data - L_tot[:, :, None, None] * spectra[0][None, None, :, :]
    valid = sigma > 0.0
    inv_var = np.where(valid, 1.0 / np.maximum(sigma, 1e-12) ** 2, 0.0)
    M = _offset_basis(V, D)
    L2 = lengths.reshape(V * D, K)

    U = np.full((K, 2), 0.04, dtype=np.float64)
    w_rob = np.ones_like(data)
    P = M.shape[1]

    for it in range(7):
        w = inv_var * w_rob
        H_eff, rhs_eff, pack = _schur_normal_eqs(L2, dS, y0, w, xi, M)
        eps = 0.04 if it < 2 else 0.016
        Q_tv = _huber_tv_matrix(U, N, eps=eps)
        U = _solve_admm(H_eff + 6.5 * Q_tv + 1e-3 * np.eye(2 * K), rhs_eff, K, U, n_iter=45)
        cf_l, rhs_ol, B_l, cf_d, rhs_od, B_d = pack
        u_vec = np.concatenate([U[:, 0], U[:, 1]])
        ab = cho_solve(cf_l, rhs_ol - B_l @ u_vec)
        c_vec = cho_solve(cf_d, rhs_od - B_d @ u_vec)
        off_l = (M @ ab[:P]).reshape(V, D, 1) + (M @ ab[P:]).reshape(V, D, 1) * xi[None, None, :]
        off_d = np.broadcast_to((M @ c_vec).reshape(V, D, 1), (V, D, F))
        pred = np.einsum("vdm,mfc->vdfc", (L2 @ U).reshape(V, D, 2), dS)
        res = y0 - np.stack([off_l, off_d], axis=-1) - pred
        r_norm = np.where(valid, np.abs(res) / np.maximum(sigma, 1e-12), 0.0)
        w_rob = np.where(r_norm <= 1.6, 1.0, 1.6 / np.maximum(r_norm, 1e-12))

    return np.ascontiguousarray(U, dtype=np.float64)
