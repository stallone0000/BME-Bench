# Control 3: Decoupled & static solver (loss-only, ignores phase delay, offsets, multipath, slips)
def _proj_simplex(U):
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


def invert(spectra, hertz, lengths, data, sigma):
    V, D, K = lengths.shape
    N = int(round(np.sqrt(K)))
    F = len(hertz)
    L2 = lengths.reshape(V * D, K)
    L_tot = L2.sum(axis=1)
    dSl = (spectra[1:, :, 0] - spectra[0:1, :, 0])  # (2, F) loss only!
    y_l = data[:, :, :, 0].reshape(V * D, F) - L_tot[:, None] * spectra[0, :, 0][None, :]
    sig_l = sigma[:, :, :, 0].reshape(V * D, F)
    w_l = np.where(sig_l > 0.0, 1.0 / np.maximum(sig_l, 1e-12) ** 2, 0.0)

    G = np.einsum("rf,mf,nf->rmn", w_l, dSl, dSl)
    b = np.einsum("rf,rf,mf->rm", w_l, y_l, dSl)

    Lap = np.zeros((K, K), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            idx = i * N + j
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= ni < N and 0 <= nj < N:
                    Lap[idx, idx] += 1.0
                    Lap[idx, ni * N + nj] -= 1.0

    lam = 15.0
    H = np.zeros((2 * K, 2 * K), dtype=np.float64)
    H[:K, :K] = (L2.T * G[:, 0, 0]) @ L2 + lam * Lap + 1e-2 * np.eye(K)
    H[K:, K:] = (L2.T * G[:, 1, 1]) @ L2 + lam * Lap + 1e-2 * np.eye(K)
    H01 = (L2.T * G[:, 0, 1]) @ L2
    H[:K, K:] = H01
    H[K:, :K] = H01.T
    rhs = np.concatenate([L2.T @ b[:, 0], L2.T @ b[:, 1]])
    u_vec = np.linalg.solve(H, rhs)
    U = np.column_stack([u_vec[:K], u_vec[K:]])
    return np.ascontiguousarray(_proj_simplex(U), dtype=np.float64)
