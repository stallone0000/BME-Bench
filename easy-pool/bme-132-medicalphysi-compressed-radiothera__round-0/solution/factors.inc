from engine.optimization import Optimization
from scipy.linalg import eigh


def solve(c, S, H, W):
    return Optimization(c).plan(S, H, W)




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
    a, b, g = 25.0, 72.0, 560.0
    # Estimate the beam loading and remove support holes from the initial fit.
    data = S.data.copy()
    for _ in range(6):
        L = A.copy()
        L[i, j] -= data
        W = eigh(L.T @ L, subset_by_index=[A.shape[1] - r, A.shape[1] - 1])[1].T
        H = L @ W.T
        data = (A[i, j] - (H @ W)[i, j]).clip(0)
    model = S.copy()
    model.data = data
    x = solve(c, model, H, W)

    def improve(H, W, x, data, n_iter):
        U = np.column_stack((P * np.sqrt(a), x * np.sqrt(g) / np.linalg.norm(x)))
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
            return 0.5 * f, np.concatenate([dh.ravel(), dw.ravel(), ds * J[i, j] * (d >= 0)])

        res = minimize(
            objective,
            np.zeros(H.size + W.size + i.size),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=n_iter, ftol=1e-11, maxcor=8),
        )
        h, w, d = unpack(res.x)
        return h, w, np.maximum(d, 0)

    for its in (50, 45):
        H, W, data = improve(H, W, x, data, its)
        model.data = data
        if its == 50:
            x = solve(c, model, H, W)
    # Recheck at the newly optimized intensity, with an additional correction
    # when the delivered field is close to the discrepancy budget.
    x = solve(c, model, H, W)
    error = np.linalg.norm(A @ x - (model @ x + H @ (W @ x))) / np.linalg.norm(A @ x)
    if error > .000515:
        g *= error / .0005
        H, W, data = improve(H, W, x, data, 25)
    return data, H, W
