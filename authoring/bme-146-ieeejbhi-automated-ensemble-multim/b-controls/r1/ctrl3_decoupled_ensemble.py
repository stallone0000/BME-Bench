"""Control 3: Decoupled / static baseline (accurate Part 1, 100-step midpoint Part 2, static Part 3 & Part 4)."""
import numpy as np

def _proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho = int(np.nonzero(u - cssv / np.arange(1, len(v) + 1) > 0)[0][-1])
    w = np.maximum(v - cssv[rho] / (rho + 1.0), 0.0)
    return w / w.sum()

def search_weights(val_preds, labels):
    P = val_preds[:, np.arange(len(labels)), labels].astype(np.float64)
    w = np.full(5, 0.2, dtype=np.float64)
    for _ in range(400):
        mix = np.maximum(w @ P, 1e-300)
        g = 0.12 * w - np.mean(P / mix[None, :], axis=1)
        if float(g @ w - g.min()) <= 1e-11:
            break
        w = _proj_simplex(w - 0.15 * g)
    return w

def reduce_panel(probability, attribution, mass, k, max_weight):
    # Naive weighted k-medoids / highest-mass greedy with clipping
    n = len(mass)
    idx = np.argsort(-mass, kind="stable")[:k]
    w = np.zeros(n, dtype=np.float64)
    sub = mass[idx].copy()
    sub = sub / sub.sum()
    for _ in range(50):
        sub = np.clip(sub, 0.0, max_weight)
        sub /= sub.sum()
        if sub.max() <= max_weight + 1e-12:
            break
    w[idx] = sub
    return w

class ClinicSession:
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.w = search_weights(val_preds, val_labels)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        # Static split conformal quantile on pre-shift val_preds
        vp_mix = np.tensordot(self.w, val_preds, axes=(0, 0))
        scores = 1.0 - vp_mix[np.arange(len(val_labels)), val_labels]
        self.q = float(np.quantile(scores, 1.0 - self.alpha))

    def observe_feedback(self, day, labels):
        pass

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        n_take = min(self.daily_cap, remaining_budget, remaining_budget // max(1, remaining_days))
        acq = np.zeros(m, dtype=bool)
        if n_take > 0:
            acq[:n_take] = True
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
