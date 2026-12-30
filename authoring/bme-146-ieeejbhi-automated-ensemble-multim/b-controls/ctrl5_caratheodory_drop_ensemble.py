"""Control 5: Strong Competent Baseline B (Exact Calib + Exact IG + HiGHS Caratheodory-25 BFS + Backward Pruning to 19)."""
import numpy as np
from scipy.optimize import linprog, minimize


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
    res = minimize(lambda w: 0.5 * w @ G @ w, np.full(k, 1.0 / k),
                   jac=lambda w: G @ w, bounds=[(0.0, 1.0)] * k,
                   constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(k)},
                   method="SLSQP", options={"ftol": 1e-15, "maxiter": 200})
    w = np.maximum(res.x, 0.0); w /= w.sum()
    return w, float(np.sum((w @ A_sub) ** 2))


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

    _, svals, Vt = np.linalg.svd(A, full_matrices=False)
    rank = int(np.sum(svals > 1e-10))
    B = A @ Vt[:rank].T
    A_eq = np.vstack([B.T, np.ones((1, N))])
    b_eq = np.zeros(rank + 1); b_eq[-1] = 1.0
    res = linprog(np.zeros(N), A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    if res.success:
        S = list(np.where(res.x > 1e-12)[0])
    else:
        S = list(np.argsort(-mass)[:k])
    while len(S) > k:
        best_i, best_o = 0, np.inf
        for i in range(len(S)):
            sub = S[:i] + S[i + 1:]
            _, o = _solve_qp(A[sub])
            if o < best_o:
                best_o, best_i = o, i
        S.pop(best_i)
    w, _ = _solve_qp(A[S])
    out = np.zeros(N, dtype=np.float64)
    out[S] = w
    return out
