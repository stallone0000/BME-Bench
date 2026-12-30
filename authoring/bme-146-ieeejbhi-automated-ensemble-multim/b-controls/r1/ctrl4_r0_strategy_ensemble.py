"""Control 4: Round 0 archived winning strategy adapted to Round 1 API.
Exact Part 1, exact Part 2, Round-0 4-channel linear mean-only affine/simplex reduce_panel (clipped to max_weight),
and static weights + myopic daily entropy acquisition + split conformal for Part 4."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

def _proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho = int(np.nonzero(u - cssv / np.arange(1, len(v) + 1) > 0)[0][-1])
    w = np.maximum(v - cssv[rho] / (rho + 1.0), 0.0)
    return w / w.sum()

def search_weights(val_preds, labels):
    P = val_preds[:, np.arange(len(labels)), labels].astype(np.float64)
    def obj(w):
        mix = np.maximum(w @ P, 1e-300)
        return float(-np.mean(np.log(mix)) + 0.06 * np.dot(w, w)), 0.12 * w - np.mean(P / mix[None, :], axis=1)
    res = minimize(
        obj, np.full(5, 0.2), jac=True, method="SLSQP",
        bounds=[(0.0, 1.0)] * 5,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(5)},
        options={"ftol": 1e-15, "maxiter": 300},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w /= w.sum()
    for _ in range(200):
        _, g = obj(w)
        if float(g @ w - g.min()) <= 1e-12:
            break
        w = _proj_simplex(w - 0.1 * g)
    return w

def _proj_capped_simplex(v, cap):
    # Project onto {w >= 0, w <= cap, sum(w) = 1} via bisection
    lo = float(np.min(v) - cap - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(v - mid, 0.0, cap)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, cap)
    return w / w.sum()

def reduce_panel(probability, attribution, mass, k, max_weight):
    # Round-0 winning strategy: match 4 linear means ONLY (Qs, Rs, Ss, Cs) via greedy + capped-simplex QP
    q = np.asarray(probability, dtype=np.float64)
    attr = np.asarray(attribution, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    mass = mass / mass.sum()
    n = len(mass)
    r = q[:, 1] + q[:, 2] + q[:, 4]
    order = np.argsort(r, kind="stable")
    cdf = np.cumsum(mass[order])
    b = np.array([r[order[min(n - 1, int(np.searchsorted(cdf, j / 6.0, side="left")))]] for j in range(1, 6)])
    mu_r = float(mass @ r)
    s_r = float(np.sqrt(max(0.0, float(mass @ ((r - mu_r) ** 2)))))
    h = max(1e-4, 0.08 * s_r)
    R = expit((r[:, None] - b[None, :]) / h)
    def std(Z):
        mu = mass @ Z
        sig = np.maximum(1e-5, np.sqrt(np.maximum(0.0, mass @ ((Z - mu) ** 2))))
        return (Z - mu) / sig
    # Round-0 matched only the 25 linear mean coordinates!
    F = np.concatenate([std(q), std(R), std(attr[:, :6]), std(attr[:, 6:14])], axis=1)  # (N, 25)
    # Greedy Frank-Wolfe selection of k points matching mean F^T v = 0
    w = np.zeros(n, dtype=np.float64)
    idx0 = int(np.argmin(np.sum(F ** 2, axis=1)))
    supp = [idx0]
    for step in range(1, k):
        # Quick fit on current support
        Fs = F[supp]
        v_s = np.full(len(supp), 1.0 / len(supp))
        G = Fs @ Fs.T + 1e-6 * np.eye(len(supp))
        for _ in range(30):
            v_s = _proj_capped_simplex(v_s - 0.1 * (G @ v_s), max_weight)
        res = v_s @ Fs
        scores = F @ res
        scores[supp] = np.inf
        supp.append(int(np.argmin(scores)))
    Fs = F[supp]
    G = Fs @ Fs.T + 1e-8 * np.eye(len(supp))
    v_s = np.full(len(supp), 1.0 / len(supp))
    L = float(np.linalg.norm(G, 2)) + 1e-6
    for _ in range(120):
        v_s = _proj_capped_simplex(v_s - (G @ v_s) / L, max_weight)
    w[supp] = v_s
    return w

class ClinicSession:
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.w = search_weights(val_preds, val_labels)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        vp = np.tensordot(self.w, val_preds, axes=(0, 0))
        self.q = float(np.quantile(1.0 - vp[np.arange(len(val_labels)), val_labels], 1.0 - self.alpha))

    def observe_feedback(self, day, labels):
        pass

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        n_take = min(self.daily_cap, remaining_budget, int(np.ceil(remaining_budget / max(1, remaining_days))))
        acq = np.zeros(m, dtype=bool)
        if n_take > 0:
            ent = -np.sum(chart_probs * np.log(np.clip(chart_probs, 1e-12, 1.0)), axis=1)
            acq[np.argsort(-ent, kind="stable")[:n_take]] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        prob = chart_probs.astype(np.float64, copy=True)
        idx = np.flatnonzero(acquired)
        if len(idx) > 0:
            prob[idx] = np.tensordot(self.w, member_probs, axes=(0, 0))
        pred_set = (1.0 - prob) <= self.q
        empty = pred_set.sum(axis=1) == 0
        if np.any(empty):
            pred_set[empty, np.argmax(prob[empty], axis=1)] = True
        return self.w.copy(), prob, pred_set
