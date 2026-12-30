"""Control 5: Strong Competent Classical Baseline (bug-free, exact Part 1 & Part 2,
linearized fixed-origin 5-channel Frank-Wolfe+QP Part 3, and classical EWMA/hedging +
myopic daily entropy quota + standard ACI + static malignant guard Part 4)."""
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
    # Polish with projected gradient if needed
    for _ in range(200):
        _, g = obj(w)
        if float(g @ w - g.min()) <= 1e-12:
            break
        w = _proj_simplex(w - 0.1 * g)
    return w

def _proj_capped_simplex(v, cap):
    lo = float(np.min(v) - cap - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.clip(v - mid, 0.0, cap))) > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, cap)
    return w / w.sum()

def reduce_panel(probability, attribution, mass, k, max_weight):
    """Strong classical heuristic: linearize all 112 moments around full-pop mean (ignoring central-mean nonlinearity)
    and run Frank-Wolfe + projected gradient on the fixed-origin 112-feature matrix."""
    q = np.asarray(probability, dtype=np.float64)
    attr = np.asarray(attribution, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    mass = mass / mass.sum()
    n = len(mass)
    if k == 1:
        w = np.zeros(n, dtype=np.float64)
        w[int(np.argmax(mass))] = 1.0
        return w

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

    Qs, Rs, Ss, Cs = std(q), std(R), std(attr[:, :6]), std(attr[:, 6:14])
    rs = (r - mu_r) / max(1e-5, s_r)
    Es = np.concatenate([Ss, Cs], axis=1)

    # Linearized (fixed-origin) 112-dim moment residuals with equal channel weighting
    def block(Z, w_ch):
        v_p = mass @ (Z ** 2)
        B = np.concatenate([Z, Z ** 2 - v_p[None, :]], axis=1)
        return B * np.sqrt(w_ch / B.shape[1])

    cov_sc_p = (Ss * mass[:, None]).T @ Cs
    cov_sc_feat = (Ss[:, :, None] * Cs[:, None, :] - cov_sc_p[None, :, :]).reshape(n, 48)
    cov_re_p = (rs * mass) @ Es
    cov_re_feat = rs[:, None] * Es - cov_re_p[None, :]
    B_cov = np.concatenate([cov_sc_feat, cov_re_feat], axis=1) * np.sqrt(1.0 / 62.0)

    Phi = np.concatenate([block(Qs, 1.0), block(Rs, 1.0), block(Ss, 1.0), block(Cs, 1.0), B_cov], axis=1)

    # Greedy Frank-Wolfe selection of k points
    norms = np.sum(Phi ** 2, axis=1)
    supp = [int(np.argmin(norms))]
    for _ in range(1, k):
        Ps = Phi[supp]
        G = Ps @ Ps.T + 1e-6 * np.eye(len(supp))
        L = float(np.linalg.norm(G, 2)) + 1e-6
        vs = np.full(len(supp), 1.0 / len(supp))
        for _it in range(25):
            vs = _proj_capped_simplex(vs - (G @ vs) / L, max_weight)
        res = vs @ Ps
        sc = Phi @ res
        sc[supp] = np.inf
        supp.append(int(np.argmin(sc)))

    # Final capped-simplex QP on the k selected points
    Ps = Phi[supp]
    G = Ps @ Ps.T + 1e-8 * np.eye(len(supp))
    L = float(np.linalg.norm(G, 2)) + 1e-6
    vs = np.full(len(supp), 1.0 / len(supp))
    for _it in range(150):
        vs = _proj_capped_simplex(vs - (G @ vs) / L, max_weight)
    w = np.zeros(n, dtype=np.float64)
    w[supp] = vs
    return w


def _raps_scores(probs, lam=0.02):
    n, k = probs.shape
    order = np.argsort(-probs, axis=1, kind="stable")
    ps = np.take_along_axis(probs, order, axis=1)
    cs = np.cumsum(ps, axis=1) + lam * np.arange(k, dtype=np.float64)[None, :]
    out = np.empty_like(probs, dtype=np.float64)
    out[np.arange(n)[:, None], order] = cs
    return out


class ClinicSession:
    """Strong classical baseline:
    - Slow EWMA / multiplicative weights (no abrupt-change restart / no exploration probe)
    - Myopic flat daily budget quota (remaining_budget / remaining_days) ranked by chart entropy
    - Standard RAPS ACI without malignant-safety risk recalibration (fixed conservative mal threshold)
    """
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.w = search_weights(val_preds, val_labels)
        self.num_days = int(num_days)
        self.budget = int(budget)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.feedback_lag = int(feedback_lag)
        self.log_w = np.log(np.clip(self.w, 1e-4, 1.0))

        # Calibrate initial RAPS threshold on val_preds
        vp = np.tensordot(self.w, val_preds, axes=(0, 0))
        sc = _raps_scores(vp)
        self.cal_scores = list(sc[np.arange(len(val_labels)), val_labels])
        self.alpha_t = float(alpha)
        self.history = {}

    def observe_feedback(self, day, labels):
        if day not in self.history:
            return
        acq, member_probs, pred_prob, pred_set = self.history.pop(day)
        idx = np.flatnonzero(acq)
        # Classical slow EWMA / Hedge weight update on acquired samples
        if len(idx) > 0:
            y_a = labels[idx]
            losses = np.empty(5, dtype=np.float64)
            for h in range(5):
                p_h = np.clip(member_probs[h, np.arange(len(idx)), y_a], 1e-6, 1.0)
                losses[h] = float(-np.mean(np.log(p_h)))
            # Mild learning rate (classic Hedge without abrupt change reset)
            self.log_w = 0.85 * self.log_w - 0.35 * losses
            self.log_w -= np.max(self.log_w)
            w_new = np.exp(self.log_w)
            w_new = 0.96 * (w_new / w_new.sum()) + 0.04 * 0.2
            self.w = w_new / w_new.sum()

        # Standard ACI update
        sc = _raps_scores(pred_prob)
        true_sc = sc[np.arange(len(labels)), labels]
        self.cal_scores.extend(true_sc.tolist())
        if len(self.cal_scores) > 384:
            self.cal_scores = self.cal_scores[-384:]
        err_day = 1.0 - float(np.mean(pred_set[np.arange(len(labels)), labels]))
        self.alpha_t = float(np.clip(self.alpha_t + 0.03 * (self.alpha - err_day), 0.005, 0.30))

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        # Myopic flat daily quota (ignores cross-day budget traps & camera quality!)
        n_take = min(self.daily_cap, remaining_budget, int(np.round(remaining_budget / max(1, remaining_days))))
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
        prob = np.clip(prob, 1e-12, 1.0)
        prob /= prob.sum(axis=1, keepdims=True)

        q_thr = float(np.quantile(self.cal_scores, 1.0 - self.alpha_t))
        sc = _raps_scores(prob)
        pred_set = sc <= q_thr + 1e-12
        empty = pred_set.sum(axis=1) == 0
        if np.any(empty):
            pred_set[empty, np.argmax(prob[empty], axis=1)] = True

        # Static malignant guard (adds argmax_M when p_mal >= 0.08 — classical heuristic)
        p_mal = prob[:, 1] + prob[:, 2] + prob[:, 4]
        has_mal = pred_set[:, 1] | pred_set[:, 2] | pred_set[:, 4]
        need_mal = (p_mal >= 0.08) & (~has_mal)
        if np.any(need_mal):
            mal_sub = prob[need_mal][:, [1, 2, 4]]
            best_m = np.array([1, 2, 4])[np.argmax(mal_sub, axis=1)]
            pred_set[need_mal, best_m] = True

        self.history[day] = (acquired.copy(), member_probs.copy(), prob.copy(), pred_set.copy())
        return self.w.copy(), prob, pred_set
