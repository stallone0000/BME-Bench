"""Control 6: Very Strong Heuristic Baseline (Exact Calib + Exact IG + 10-Restart Exact-QR 1-Swap)."""
import numpy as np
from scipy.optimize import minimize


def search_weights(val_preds, labels):
    P = val_preds[:, np.arange(len(labels)), labels]
    def fun_grad(w):
        wp = np.maximum(w @ P, 1e-300)
        return -np.mean(np.log(wp)) + 0.06 * np.sum(w * w), 0.12 * w - np.mean(P / wp[None, :], axis=1)
    res = minimize(fun_grad, np.full(5, 0.2), jac=True, method="SLSQP",
                   bounds=[(0.0, 1.0)] * 5,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(5)},
                   options={"ftol": 1e-15, "maxiter": 500})
    w = np.maximum(res.x, 0.0)
    return (w / w.sum()).astype(np.float64)


def _solve_qp(A_sub):
    k = A_sub.shape[0]
    G = A_sub @ A_sub.T
    Kmat = np.empty((k + 1, k + 1))
    Kmat[:k, :k] = G
    Kmat[np.diag_indices(k)] += 1e-14
    Kmat[:k, k] = 1.0; Kmat[k, :k] = 1.0; Kmat[k, k] = 0.0
    rhs = np.zeros(k + 1); rhs[k] = 1.0
    try:
        sol = np.linalg.solve(Kmat, rhs)
        w = sol[:k]
        if np.all(w >= -1e-13):
            w = np.maximum(w, 0.0); w /= w.sum()
            return w, float(np.sum((w @ A_sub) ** 2))
    except np.linalg.LinAlgError:
        pass
    active = np.ones(k, dtype=bool)
    for _ in range(2 * k):
        idx = np.where(active)[0]
        m = len(idx)
        if m == 0:
            break
        Km = np.empty((m + 1, m + 1))
        Km[:m, :m] = G[np.ix_(idx, idx)]
        Km[np.diag_indices(m)] += 1e-14
        Km[:m, m] = 1.0; Km[m, :m] = 1.0; Km[m, m] = 0.0
        r = np.zeros(m + 1); r[m] = 1.0
        try:
            sol = np.linalg.solve(Km, r)
        except np.linalg.LinAlgError:
            break
        wm = sol[:m]
        if np.all(wm >= -1e-13):
            w = np.zeros(k); w[idx] = np.maximum(wm, 0.0); w /= w.sum()
            grad = G @ w; lam = w @ grad
            if np.min(grad) >= lam - 1e-11:
                return w, float(np.sum((w @ A_sub) ** 2))
            active[int(np.argmin(grad))] = True
        else:
            active[idx[int(np.argmin(wm))]] = False
    res = minimize(lambda w: 0.5 * w @ G @ w, np.full(k, 1.0 / k),
                   jac=lambda w: G @ w, bounds=[(0.0, 1.0)] * k,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)},
                   method="SLSQP", options={"ftol": 1e-15, "maxiter": 200})
    w = np.maximum(res.x, 0.0); w /= w.sum()
    return w, float(np.sum((w @ A_sub) ** 2))


def _one_swap(A, S):
    S = list(S)
    w, best_obj = _solve_qp(A[S])
    for _ in range(25):
        improved = False
        for pos in range(len(S)):
            rest = S[:pos] + S[pos + 1:]
            A_r = A[rest]
            p0 = A_r[0]
            U = (A_r[1:] - p0).T
            Q, _ = np.linalg.qr(U, mode="reduced")
            r0 = -p0 - Q @ (Q.T @ (-p0))
            r0_n2 = float(r0 @ r0)
            Dmat = A - p0[None, :]
            proj = Dmat @ Q
            e_n2 = np.sum(Dmat ** 2, axis=1) - np.sum(proj ** 2, axis=1)
            aff = r0_n2 - ((Dmat @ r0) ** 2) / np.maximum(e_n2, 1e-18)
            aff[S] = np.inf
            best_c, best_cw, best_co = None, None, best_obj
            for cand in np.argsort(aff)[:8]:
                if aff[cand] >= best_co:
                    break
                c_S = rest + [int(cand)]
                cw, co = _solve_qp(A[c_S])
                if co < best_co - 1e-15:
                    best_co, best_c, best_cw = co, int(cand), cw
            if best_c is not None:
                S = rest + [best_c]; w, best_obj = best_cw, best_co; improved = True
        if not improved:
            break
    return S, w, best_obj


def reduce_panel(probability, attribution, mass, k):
    N = len(mass)
    r = probability[:, [1, 2, 4]].sum(axis=1)
    order = np.argsort(r, kind="mergesort")
    cm = np.cumsum(mass[order])
    b = np.array([r[order[min(int(np.searchsorted(cm, j / 6.0, side="left")), N - 1)]] for j in range(1, 6)])
    s = np.sqrt(np.sum(mass * (r - np.sum(mass * r)) ** 2))
    h = max(1e-4, 0.08 * s)
    arg = (b[None, :] - r[:, None]) / h
    z_risk = np.where(arg >= 0.0, np.exp(-arg) / (1.0 + np.exp(-arg)), 1.0 / (1.0 + np.exp(arg)))

    mats = [probability, z_risk, attribution[:, 0:6], attribution[:, 6:14]]
    Zs = []
    for M in mats:
        mu = mass @ M
        sig = np.maximum(1e-5, np.sqrt(mass @ ((M - mu) ** 2)))
        Zs.append(((M - mu) / sig) / np.sqrt(M.shape[1]))
    A = np.hstack(Zs)

    # 10 independent restarts (1 FCFW + 9 random) with exact-QR 1-swap
    S0 = [int(np.argmin(np.sum(A ** 2, axis=1)))]
    w0 = np.array([1.0])
    for _ in range(k - 1):
        dots = A @ (w0 @ A[S0]); dots[S0] = np.inf
        S0.append(int(np.argmin(dots)))
        w0, _ = _solve_qp(A[S0])
    best_S, best_w, best_obj = _one_swap(A, S0)
    rng = np.random.default_rng(42)
    for _ in range(9):
        S2, w2, o2 = _one_swap(A, rng.choice(N, size=k, replace=False))
        if o2 < best_obj:
            best_S, best_w, best_obj = S2, w2, o2

    out = np.zeros(N, dtype=np.float64)
    out[best_S] = best_w
    return out
