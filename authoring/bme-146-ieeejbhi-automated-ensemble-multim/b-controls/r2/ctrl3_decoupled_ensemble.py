"""Control 3 (decoupled/static/naive): exact Part 1, naive Part 3, static non-calendar Part 4."""
import numpy as np
from scipy.optimize import minimize


def _proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho = int(np.flatnonzero(u - cssv / np.arange(1, len(v) + 1) > 0)[-1])
    w = np.maximum(v - cssv[rho] / (rho + 1), 0.0)
    return w / w.sum()


def search_weights(val_preds, labels):
    P = np.asarray(val_preds, dtype=np.float64)[:, np.arange(len(labels)), labels]
    def fg(w):
        mix = np.maximum(1e-300, w @ P)
        return float(-np.mean(np.log(mix)) + 0.06 * np.sum(w * w)), 0.12 * w - np.mean(P / mix[None, :], axis=1)
    res = minimize(fg, np.full(5, 0.2), jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * 5,
                   constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda x: np.ones(5)}],
                   options={"ftol": 1e-14, "maxiter": 300})
    return _proj_simplex(res.x)


def reduce_panel(probability, attribution, mass, k, max_weight):
    # Naive highest-mass top-k ignoring sequential routing & moments
    n = len(mass)
    idx = np.argsort(-mass, kind="stable")[:k]
    w = np.zeros(n, dtype=np.float64)
    w[idx] = np.minimum(max_weight, mass[idx] / np.sum(mass[idx]))
    rem = 1.0 - w.sum()
    if rem > 0:
        for i in idx:
            add = min(max_weight - w[i], rem)
            w[i] += add
            rem -= add
    return w / w.sum()


class ClinicSession:
    """Static weights, fixed daily budget split, ignoring shared service calendar & escalation."""
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.weights = search_weights(val_preds, val_labels)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)

    def observe_feedback(self, day, labels):
        pass

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        n_take = min(self.daily_cap, remaining_budget, remaining_budget // max(1, remaining_days))
        acq = np.zeros(m, dtype=bool)
        if n_take > 0:
            ent = -np.sum(chart_probs * np.log(np.maximum(1e-12, chart_probs)), axis=1)
            acq[np.argsort(-ent, kind="stable")[:n_take]] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        prob = chart_probs.astype(np.float64, copy=True)
        idx = np.flatnonzero(acquired)
        if len(idx) > 0:
            prob[idx] = np.tensordot(self.weights, member_probs, axes=(0, 0))
        prob = np.clip(prob, 0.0, 1.0)
        prob /= prob.sum(axis=1, keepdims=True)
        pred_set = np.zeros_like(prob, dtype=bool)
        # Naive cumulative 1-alpha set (ignores escalation and cost-weighted omission)
        for i in range(len(prob)):
            order = np.argsort(-prob[i], kind="stable")
            cs = 0.0
            for c in order:
                pred_set[i, c] = True
                cs += prob[i, c]
                if cs >= 1.0 - self.alpha:
                    break
        return self.weights.copy(), prob, pred_set
