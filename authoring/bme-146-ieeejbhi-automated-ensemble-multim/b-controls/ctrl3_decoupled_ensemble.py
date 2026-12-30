"""Control 3: Exact calibration + decoupled Diagnosis/Risk-only reduction (ignoring attribution)."""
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


def reduce_panel(probability, attribution, mass, k):
    # Decoupled: matches only diagnosis + risk, ignores attribution completely
    N = len(mass)
    r = probability[:, [1, 2, 4]].sum(axis=1)
    order = np.argsort(r, kind="mergesort")
    cm = np.cumsum(mass[order])
    b = np.array([r[order[min(int(np.searchsorted(cm, j / 6.0, side="left")), N - 1)]] for j in range(1, 6)])
    s = np.sqrt(np.sum(mass * (r - np.sum(mass * r)) ** 2))
    h = max(1e-4, 0.08 * s)
    z_risk = 1.0 / (1.0 + np.exp(np.clip((b[None, :] - r[:, None]) / h, -500.0, 500.0)))
    mats = [probability, z_risk]
    Zs = []
    for M in mats:
        mu = mass @ M
        sig = np.maximum(1e-5, np.sqrt(mass @ ((M - mu) ** 2)))
        Zs.append((M - mu) / sig)
    A = np.hstack(Zs)  # (N, 11)
    # Exact Caratheodory via LP on 11 cols (<= 12 nonzeros <= 19!)
    from scipy.optimize import linprog
    A_eq = np.vstack([A[:, :10].T, np.ones((1, N))])
    b_eq = np.zeros(11); b_eq[-1] = 1.0
    res = linprog(np.zeros(N), A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    if res.success:
        v = np.maximum(res.x, 0.0)
        idx = np.argsort(-v)[:k]
        out = np.zeros(N, dtype=np.float64)
        out[idx] = v[idx] / v[idx].sum()
        return out
    idx = np.argsort(-mass)[:k]
    out = np.zeros(N, dtype=np.float64)
    out[idx] = mass[idx] / mass[idx].sum()
    return out
