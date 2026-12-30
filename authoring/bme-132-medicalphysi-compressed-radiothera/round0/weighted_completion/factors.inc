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
    P, G = banks(c)
    A = E + H @ W + S.toarray()
    i, j = S.nonzero()
    r = H.shape[1]

    def fit(u, g):
        def operators(X):
            q, s, _ = np.linalg.svd(X, full_matrices=False)
            scale = np.sqrt(1 + s**2)
            return (
                lambda a: a + q @ ((q.T @ a) * (scale - 1)[:, None]),
                lambda a: a + q @ ((q.T @ a) * (1 / scale - 1)[:, None]),
            )

        left, li = operators(g)
        right, ri = operators(u)
        data = S.data.copy()
        for _ in range(12):
            L = A.copy()
            L[i, j] -= data
            Z = left(right(L.T).T)
            V = eigh(Z.T @ Z, subset_by_index=[A.shape[1] - r, A.shape[1] - 1])[1]
            h = li(Z @ V)
            w = ri(V).T
            data = (A[i, j] - (h @ w)[i, j]).clip(0)
        return data, h, w

    vals, H, W = fit(P * 1.8, G * 2.2)
    sp = S.copy()
    sp.data = vals
    x = solve(c, sp, H, W)
    return fit(np.column_stack([P * 1.8, 6 * x / np.linalg.norm(x)]), G * 2.2)
