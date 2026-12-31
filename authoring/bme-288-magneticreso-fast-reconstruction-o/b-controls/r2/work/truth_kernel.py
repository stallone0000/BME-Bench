"""B-private: MMSE local kernel bank given a field and gains (truth or estimate)."""
import numpy as np

N, J = 32, 5
HH = np.clip(np.arange(N)[:, None] + np.arange(J)[None, :] - 2, 0, N - 1)


def kernel_bank(scan, field, G, weights, lam_scale=1.0, use_cov=True, use_beta=True, use_time=True, ridge=1e-9):
    ref = scan['reference'].reshape(scan['reference'].shape[0], -1)  # (C,R)
    C = ref.shape[0]
    L = scan['moving'].shape[0]
    r = scan['xy'].reshape(-1, 2)
    sel = weights.ravel() > 1e-6 * weights.max()
    w = weights.ravel()[sel]
    r = r[sel]
    ref = ref[:, sel]
    cov = scan['cov'] if use_cov else np.eye(C)
    sigma2 = float(scan['sigma']) ** 2 * lam_scale
    bank = np.zeros((N, L, C, J, C), complex)
    for l in range(L):
        beta = scan['beta'][l] if use_beta else 0.0
        mov = scan['moving'][l].reshape(C, -1)[:, sel] * G[l][:, None]
        Fl = field[l].ravel()[sel]
        for i in range(N):
            hs, first = np.unique(HH[i], return_index=True)
            t = scan['te'] + (hs - N / 2) * scan['dwell'][l]
            if not use_time:
                t = np.full_like(t, scan['te'])
            off = scan['offsets'][i, l, first].astype(np.float64)  # (nh,2)
            ph = np.exp(-2j * np.pi * off @ r.T)  # (nh,R)
            if True:
                ph = ph * np.exp(2j * np.pi * t[:, None] * Fl[None])
            S = (ph[:, None, :] * mov[None]).reshape(-1, len(w)).T  # (R, nh*C)
            nh = len(hs)
            K = np.empty((nh, nh), complex)
            for a in range(nh):
                for b in range(nh):
                    K[a, b] = beta ** (hs[a] - hs[b]) if hs[a] >= hs[b] else np.conj(beta ** (hs[b] - hs[a]))
            Q = np.kron(K, cov)
            A = (S.conj().T * w) @ S / N ** 2 + sigma2 * Q.conj()
            A += ridge * np.trace(A).real / len(A) * np.eye(len(A))
            rhs = (S.conj().T * w) @ ref.T / N ** 2  # (nh*C, C_out)
            U = np.linalg.solve(A, rhs)  # columns = outputs
            Wh = U.T.reshape(C, nh, C)  # (o,h,c)
            for a in range(nh):
                bank[i, l, :, first[a], :] = Wh[:, a, :]
    return bank
