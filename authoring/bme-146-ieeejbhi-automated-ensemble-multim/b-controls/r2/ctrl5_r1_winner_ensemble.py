"""Control 5 (archived Round 1 winning strategy adapted to Round 2 interface):
- Exact Part 1 simplex calibration
- Straight-line IG (from ctrl3_straight_ig.py — R1 had linear path t*dx, t*dc, not curved 2t-t^2)
- Single-node root-only fully corrective sparse panel reduction (R1 had no 7-node sequential routing!)
- R1 causal triage shift (adaptive weights + conformal sets, but no R2 shared service calendar
  load[t] <= 42 and no R2 malignant >= 0.08 escalation rule!).
"""
import math
import numpy as np
from scipy.optimize import lsq_linear, minimize

MAL_IDX = np.array([1, 2, 4], dtype=np.int64)


def _proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho = int(np.flatnonzero(u - cssv / np.arange(1, len(v) + 1) > 0)[-1])
    w = np.maximum(v - cssv[rho] / (rho + 1), 0.0)
    return w / w.sum()


def search_weights(val_preds, labels):
    P = np.asarray(val_preds, dtype=np.float64)[:, np.arange(len(labels)), labels]
    k = P.shape[0]
    def fg(w):
        mix = np.maximum(1e-300, w @ P)
        return float(-np.mean(np.log(mix)) + 0.06 * np.sum(w * w)), 0.12 * w - np.mean(P / mix[None, :], axis=1)
    res = minimize(fg, np.full(k, 1.0 / k), jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                   constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda x: np.ones(k)}],
                   options={"ftol": 1e-15, "maxiter": 400})
    return _proj_simplex(res.x)


def reduce_panel(probability, attribution, mass, k, max_weight):
    """R1 single-node root-only fully corrective sparse reduction (no 7-node routing!)."""
    N = len(mass)
    p = np.asarray(mass, dtype=np.float64)
    p = p / p.sum()
    if k == 1:
        v = np.zeros(N, dtype=np.float64)
        v[int(np.argmax(p))] = 1.0
        return v
    q = np.asarray(probability, dtype=np.float64)
    attr = np.asarray(attribution, dtype=np.float64)
    def std(Z):
        mu = p @ Z
        sd = np.maximum(1e-5, np.sqrt(np.maximum(0.0, p @ ((Z - mu) ** 2))))
        return (Z - mu) / sd
    Qs, Ss, Cs = std(q), std(attr[:, :6]), std(attr[:, 6:])
    A = np.vstack([Qs.T, (Qs * Qs).T, Ss.T, Cs.T, np.ones((1, N)) * 50.0])
    t = np.concatenate([np.zeros(6), p @ (Qs * Qs), np.zeros(6), np.zeros(8), np.array([50.0])])
    supp = [int(np.argmax(p))]
    while len(supp) < k:
        ws = lsq_linear(A[:, supp], t, bounds=(0.0, max_weight), max_iter=100).x
        sc = A.T @ (t - A[:, supp] @ ws)
        sc[supp] = -np.inf
        supp.append(int(np.argmax(sc)))
    ws = lsq_linear(A[:, supp], t, bounds=(0.0, max_weight), max_iter=150).x
    v = np.zeros(N, dtype=np.float64)
    v[supp] = np.clip(ws, 0.0, max_weight)
    v /= max(1e-12, v.sum())
    return v


class ClinicSession:
    """R1 adaptive causal triage session (unaware of R2 shared service calendar & escalation rule)."""
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.weights = search_weights(val_preds, val_labels)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.mem_hist = {}
        self.acq_hist = {}
        self.fb_p = []
        self.fb_y = []

    def observe_feedback(self, day, labels):
        day = int(day)
        if day in self.mem_hist:
            idx = np.flatnonzero(self.acq_hist[day])
            if len(idx) > 0:
                self.fb_p.append(self.mem_hist[day])
                self.fb_y.append(labels[idx])
                P_rec = np.concatenate(self.fb_p[-4:], axis=1)
                y_rec = np.concatenate(self.fb_y[-4:], axis=0)
                if len(y_rec) >= 16:
                    self.weights = search_weights(P_rec, y_rec)

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        acq = np.zeros(m, dtype=bool)
        if remaining_budget <= 0 or self.daily_cap <= 0:
            return acq
        ent = -np.sum(chart_probs * np.log(np.maximum(1e-12, chart_probs)), axis=1)
        # R1 style aggressive acquisition on high-entropy days (violates R2 shared calendar!)
        n_high = int(np.sum(ent > 1.15))
        n_take = min(self.daily_cap, remaining_budget, max(remaining_budget // max(1, remaining_days), min(32, n_high)))
        if n_take > 0:
            acq[np.argsort(-ent, kind="stable")[:n_take]] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        day = int(day)
        self.acq_hist[day] = acquired.copy()
        self.mem_hist[day] = member_probs.copy()
        prob = chart_probs.astype(np.float64, copy=True)
        idx = np.flatnonzero(acquired)
        if len(idx) > 0:
            prob[idx] = np.tensordot(self.weights, member_probs, axes=(0, 0))
        prob = np.clip(prob, 0.0, 1.0)
        prob /= prob.sum(axis=1, keepdims=True)
        pred_set = np.zeros_like(prob, dtype=bool)
        for i in range(len(prob)):
            order = np.argsort(-prob[i], kind="stable")
            cs = 0.0
            for c in order:
                pred_set[i, c] = True
                cs += prob[i, c]
                if cs >= 1.0 - self.alpha:
                    break
        return self.weights.copy(), prob, pred_set
