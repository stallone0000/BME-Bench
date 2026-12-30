# Modified under Apache-2.0. Quiet positive-rank path and calibration interface.
import numpy as np
import scipy

from sklearn.utils.extmath import randomized_svd


def split(A: np.ndarray, threshold_perc: float = 1, rank: int = 5):
    tol = np.max(A) * threshold_perc * 0.01
    S = np.where(A > tol, A, 0)
    if rank == 0:
        S = scipy.sparse.csr_matrix(S)
        return S
    else:
        [U, svd_S, V] = randomized_svd(A - S, n_components=rank + 1, random_state=0)
        H = U[:, :rank]
        W = np.diag(svd_S[:rank]) @ V[:rank, :]
        S = scipy.sparse.csr_matrix(S)
        return S, H, W


# Extension point
from scipy.linalg import eigh
from .course import schedule


def banks(c):
    b, ny, nx = c["shape"]
    y, x = np.mgrid[-1 : 1 : complex(ny), -1 : 1 : complex(nx)].reshape(2, -1)
    profiles = np.stack([np.ones(len(x)), np.exp(-1.8 * (x * x + y * y)), x, y], axis=1)
    P = np.kron(np.eye(b), profiles / np.linalg.norm(profiles, axis=0))
    roi = []
    for k in range(4):
        w = c["cc"] * (c["region"] == k)
        offsets = c["xyz"] - np.average(c["xyz"], weights=w, axis=0)
        roi.append(w[:, None] * np.column_stack((np.ones(len(w)), offsets)))
    G = np.hstack(roi)
    return P, G / np.linalg.norm(G, axis=0)


def calibrate(c, S, H, W, E):
    from scipy.optimize import minimize

    P, G = banks(c)
    A = E + H @ W + S.toarray()
    i, j = S.nonzero()
    r = H.shape[1]
    # Fit both field banks while emphasizing the smaller adjoint errors.
    a, b, g = 45.0, 1050.0, 135.0
    # Estimate the beam loading and remove support holes from the initial fit.
    data = S.data.copy()
    for _ in range(6):
        L = A.copy()
        L[i, j] -= data
        W = eigh(L.T @ L, subset_by_index=[A.shape[1] - r, A.shape[1] - 1])[1].T
        H = L @ W.T
        data = (A[i, j] - (H @ W)[i, j]).clip(0)
    x = schedule(c, A)

    # Preserve individual field contributions across the commissioned windows.
    def beam_modes(x):
        b, h, w = c["shape"]
        selector = np.eye(b).repeat(h * w, axis=1)
        modes = (x[:, None, :] * selector).reshape(len(x) * b, -1).T
        return modes / np.maximum(np.linalg.norm(modes, axis=0), 1e-12)

    def improve(H, W, x, data, n_iter):
        U = np.column_stack((P * np.sqrt(a), beam_modes(x) * np.sqrt(g / len(x))))
        V = G * np.sqrt(b)

        # Whiten Gauss-Newton diagonal blocks using the short mode banks.
        def precond(M, R, T):
            gram = R.T @ R
            C = np.linalg.inv(np.linalg.cholesky(gram)).T
            l, Q = eigh((T.T @ R @ C).T @ (T.T @ R @ C))
            C = C @ Q
            basis, s, _ = np.linalg.svd(M, full_matrices=False)
            lo = 1 / np.sqrt(1 + l)
            delta = 1 / np.sqrt(1 + l + s[:, None] ** 2) - lo

            def apply(Z, back=False):
                if back:
                    Z = Z @ C
                Z = Z * lo + basis @ (delta * (basis.T @ Z))
                return Z if back else Z @ C.T

            return apply

        left = precond(V, W.T, U)
        right = precond(U, H, V)
        ds = 1 / np.sqrt(1 + np.sum(V * V, axis=1)[i] + np.sum(U * U, axis=1)[j])

        def unpack(z):
            h = H + left(z[: H.size].reshape(H.shape))
            w = W + right(z[H.size : H.size + W.size].reshape(W.T.shape)).T
            raw = data + ds * z[-i.size :]
            return h, w, raw

        def objective(z):
            h, w, d = unpack(z)
            e = h @ w - A
            e[i, j] += np.maximum(d, 0)
            eu = e @ U
            ve = V.T @ e
            f = np.sum(e * e) + np.sum(eu * eu) + np.sum(ve * ve)
            J = e + eu @ U.T + V @ ve
            dh = left(J @ w.T, True)
            dw = right(J.T @ h, True)
            return 0.5 * f, np.concatenate(
                [dh.ravel(), dw.ravel(), ds * J[i, j] * (d >= 0)]
            )

        res = minimize(
            objective,
            np.zeros(H.size + W.size + i.size),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=n_iter, ftol=1e-11, maxcor=8),
        )
        h, w, d = unpack(res.x)
        return h, w, np.maximum(d, 0)

    # Rebuild the block scalings after rotating the scatter subspace.
    # Increase the adjoint penalty gradually, especially for weak moment fits.
    denom = np.linalg.norm(A.T @ G)
    for _ in range(2):
        H, W, data = improve(H, W, x, data, 180)
        error = A - H @ W
        error[i, j] -= data
        sensitivity = np.linalg.norm(error.T @ G) / denom
        b *= np.clip(sensitivity / 0.00055, 1.15, 1.48)
        if np.linalg.norm(error @ P) > 0.00185 * np.linalg.norm(A @ P):
            a *= 1.17
            g *= 1.17
    H, W, data = improve(H, W, x, data, 180)
    # Use a longer final fit when sparse rays leave large moment errors.
    # Raise the two forward penalties as well to limit response drift.
    error = A - H @ W
    error[i, j] -= data
    if np.linalg.norm(error.T @ G) > 0.00089 * denom:
        b *= 2.15
        a *= 1.55
        g *= 1.5
        H, W, data = improve(H, W, x, data, 260)
    # Check individual field contributions under the commissioned schedule.
    error = A - H @ W
    error[i, j] -= data
    modes = beam_modes(x)
    if np.linalg.norm(error @ modes) > 0.00055 * np.linalg.norm(A @ modes):
        g *= 1.3
        H, W, data = improve(H, W, x, data, 32)
    return data, H, W
