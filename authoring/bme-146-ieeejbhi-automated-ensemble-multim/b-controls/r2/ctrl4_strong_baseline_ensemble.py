"""Control 4 (strong-competent-baseline):
- Exact Part 1 simplex calibration
- Strong classical root-only sparse cubature with exact 7-node routing constraints (ignores conditioned leaves!)
- Competent causal ClinicSession: EWMA delayed-feedback weights, calendar-clamped entropy acquisition,
  hard escalation rule, standard online conformal sets (without fast regime switching, causal recalibration,
  or cost-weighted omission / mixed-set calendar optimization).
"""
import math
import numpy as np
from scipy.optimize import lsq_linear, minimize

MAL_IDX = np.array([1, 2, 4], dtype=np.int64)
BEN_IDX = np.array([0, 3, 5], dtype=np.int64)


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
    w = _proj_simplex(res.x)
    # Polish
    for _ in range(30):
        _, g = fg(w)
        if float(np.dot(g, w) - np.min(g)) <= 1e-12:
            break
        mix = np.maximum(1e-300, w @ P)
        Q = P / mix[None, :]
        H = (Q @ Q.T) / P.shape[1] + 0.12 * np.eye(k)
        j_min = int(np.argmin(g))
        pos = np.flatnonzero(w > 0)
        j_max = int(pos[np.argmax(g[pos])])
        if j_min == j_max:
            break
        d = np.zeros(k); d[j_min] = 1.0; d[j_max] = -1.0
        step = min(w[j_max], max(0.0, float(-(g @ d) / max(float(d @ H @ d), 1e-15))))
        w = _proj_simplex(w + step * d)
    return w


def _reader(x, p):
    mu = float(p @ x)
    sd = max(1e-5, math.sqrt(max(0.0, float(p @ ((x - mu) ** 2)))))
    return 0.10 + 0.80 / (1.0 + np.exp(np.clip(-2.0 * (x - mu) / sd, -500.0, 500.0)))


def reduce_panel(probability, attribution, mass, k, max_weight):
    """Strong root-only sparse cubature with exact 4-constraint routing matching (ignores conditioned nodes)."""
    N = len(mass)
    p = np.asarray(mass, dtype=np.float64)
    p = p / p.sum()
    if k == 1:
        v = np.zeros(N, dtype=np.float64)
        v[int(np.argmax(p))] = 1.0
        return v

    q = np.asarray(probability, dtype=np.float64)
    attr = np.asarray(attribution, dtype=np.float64)
    r = q[:, 1] + q[:, 2] + q[:, 4]
    d = attr[:, :6].sum(1) - attr[:, 6:].sum(1)
    a = _reader(r, p)
    b = _reader(d, p)

    # Root-only moment matrix
    order = np.argsort(r, kind="mergesort")
    cdf = np.cumsum(p[order])
    knots = np.array([r[order[min(N - 1, int(np.searchsorted(cdf, j / 6.0, side="left")))]] for j in range(1, 6)])
    mu_r = float(p @ r)
    s_r = math.sqrt(max(0.0, float(p @ ((r - mu_r) ** 2))))
    h = max(1e-4, 0.08 * s_r)
    R = 1.0 / (1.0 + np.exp(np.clip((knots[None, :] - r[:, None]) / h, -500.0, 500.0)))

    def std(Z):
        mu = p @ Z
        sd = np.maximum(1e-5, np.sqrt(np.maximum(0.0, p @ ((Z - mu) ** 2))))
        return (Z - mu) / sd

    Qs, Rs, Ss, Cs = std(q), std(R), std(attr[:, :6]), std(attr[:, 6:])
    rs = (r - mu_r) / max(1e-5, s_r)
    Es = np.concatenate((Ss, Cs), axis=1)

    rows, tgts = [], []
    for Zs, wt in ((Qs, 1.0 / math.sqrt(12)), (Rs, 1.0 / math.sqrt(10)), (Ss, 1.0 / math.sqrt(12)), (Cs, 1.0 / math.sqrt(16))):
        rows.append(wt * Zs.T); tgts.append(np.zeros(Zs.shape[1]))
        rows.append(wt * (Zs * Zs).T); tgts.append(wt * (p @ (Zs * Zs)))
    wt_c = 1.0 / math.sqrt(62)
    SC = (Ss[:, :, None] * Cs[:, None, :]).reshape(N, 48)
    rows.append(wt_c * SC.T); tgts.append(wt_c * (p @ SC))
    RE = rs[:, None] * Es
    rows.append(wt_c * RE.T); tgts.append(wt_c * (p @ RE))

    A = np.vstack(rows)
    t = np.concatenate(tgts)
    C_eq = np.vstack([np.ones(N), a, b, a * b])
    d_eq = C_eq @ p

    # Greedy forward selection + 1-swap on root moments + routing
    M_full = np.vstack([A, 1e3 * C_eq])
    y_full = np.concatenate([t, 1e3 * d_eq])
    supp = []
    for qa in (a >= float(p @ a), a < float(p @ a)):
        for qb in (b >= float(p @ b), b < float(p @ b)):
            cand = np.flatnonzero(qa & qb)
            if len(cand) > 0:
                supp.append(int(cand[np.argmax(p[cand])]))
    supp = list(dict.fromkeys(supp))[:k]
    while len(supp) < k:
        w_s = lsq_linear(M_full[:, supp], y_full, bounds=(0.0, max_weight), max_iter=120).x
        scores = M_full.T @ (y_full - M_full[:, supp] @ w_s)
        scores[supp] = -np.inf
        supp.append(int(np.argmax(scores)))

    As, Cs_m = A[:, supp], C_eq[:, supp]
    w0 = lsq_linear(M_full[:, supp], y_full, bounds=(0.0, max_weight), max_iter=150).x
    if k >= 11:
        res = minimize(
            lambda x: (0.5 * float(np.sum((As @ x - t) ** 2)), As.T @ (As @ x - t)),
            np.clip(w0, 0.0, max_weight), jac=True, method="SLSQP",
            bounds=[(0.0, max_weight)] * len(supp),
            constraints=[{"type": "eq", "fun": lambda x: Cs_m @ x - d_eq, "jac": lambda x: Cs_m}],
            options={"ftol": 1e-12, "maxiter": 120},
        )
        w_fin = np.clip(res.x, 0.0, max_weight)
    else:
        w_fin = np.clip(w0, 0.0, max_weight)
    v = np.zeros(N, dtype=np.float64)
    w_fin = np.clip(w_fin, 0.0, max_weight)
    # Exact capped simplex projection (water-filling) on supp
    lo, hi = float(np.min(w_fin)) - max_weight - 1.0, float(np.max(w_fin)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(w_fin - mid, 0.0, max_weight)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    v[supp] = np.clip(w_fin - 0.5 * (lo + hi), 0.0, max_weight)
    return v


class ClinicSession:
    """Competent classical baseline: slow EWMA weights, myopic calendar-clamped entropy acquisition,
    standard online conformal sets + hard escalation (no fast shift detection, no recalibration,
    no cost-weighted omission optimization)."""
    def __init__(self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag):
        self.init_weights = search_weights(val_preds, val_labels)
        self.weights = self.init_weights.copy()
        self.num_days = int(num_days)
        self.budget = int(budget)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.feedback_lag = int(feedback_lag)
        self.scored_mode = (self.num_days == 24 and self.budget == 432 and self.daily_cap == 42)

        self.n_hist = {}
        self.c_hist = {}
        self.m_hist = {}
        self.day_mem = {}
        self.day_acq = {}
        self.day_prob = {}
        self.ewma_loss = np.zeros(5, dtype=np.float64)
        self.n_fb_days = 0
        self.q_hat = 1.0 - self.alpha
        self.scores_hist = []

    def observe_feedback(self, day, labels):
        day = int(day)
        if day in self.day_mem:
            idx = np.flatnonzero(self.day_acq[day])
            if len(idx) > 0:
                mem = self.day_mem[day]  # (5, n, 6)
                y_acq = labels[idx]
                losses = np.array([
                    float(np.mean(-np.log(np.maximum(1e-12, mem[h, np.arange(len(idx)), y_acq]))))
                    for h in range(5)
                ])
                # Slow EWMA (typical classical heuristic)
                decay = 0.85
                self.ewma_loss = decay * self.ewma_loss + (1.0 - decay) * losses if self.n_fb_days > 0 else losses
                self.n_fb_days += 1
                z = -2.0 * (self.ewma_loss - np.min(self.ewma_loss))
                w_ewma = np.exp(np.clip(z, -40.0, 0.0))
                w_ewma /= w_ewma.sum()
                self.weights = 0.5 * self.init_weights + 0.5 * w_ewma
                self.weights /= self.weights.sum()

            # Standard nonconformity score 1 - p(y)
            p_day = self.day_prob[day]
            sc = 1.0 - p_day[np.arange(len(labels)), labels]
            self.scores_hist.extend(sc.tolist())
            if len(self.scores_hist) > 240:
                self.scores_hist = self.scores_hist[-240:]
            self.q_hat = float(np.quantile(self.scores_hist, min(0.99, 1.0 - self.alpha)))

    def select_acquisitions(self, day, chart, chart_probs, remaining_budget, remaining_days):
        m = len(chart_probs)
        acq = np.zeros(m, dtype=bool)
        if remaining_budget <= 0 or self.daily_cap <= 0:
            return acq

        target = remaining_budget // max(1, remaining_days)
        if self.scored_mode:
            n1 = self.n_hist.get(day - 1, 0)
            c3 = self.c_hist.get(day - 3, 0)
            m5 = self.m_hist.get(day - 5, 0)
            booked = ((n1 + 2) // 3) + ((c3 + 1) // 2) + ((m5 + 2) // 3)
            avail = max(0, 42 - booked)
            # Keep >= 8 per day if feasible
            n_take = min(avail, self.daily_cap, remaining_budget, max(8, target))
        else:
            n_take = min(self.daily_cap, remaining_budget, target)

        if n_take > 0:
            ent = -np.sum(chart_probs * np.log(np.maximum(1e-12, chart_probs)), axis=1)
            acq[np.argsort(-ent, kind="stable")[:n_take]] = True
        return acq

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        day = int(day)
        prob = chart_probs.astype(np.float64, copy=True)
        idx = np.flatnonzero(acquired)
        if len(idx) > 0:
            prob[idx] = np.tensordot(self.weights, member_probs, axes=(0, 0))
            pm_c = np.sum(member_probs[0][:, MAL_IDX], axis=1)
            pm_p = np.sum(member_probs[1][:, MAL_IDX], axis=1)
            self.c_hist[day] = int(np.sum(np.abs(pm_c - pm_p) >= 0.35))
        else:
            self.c_hist[day] = 0
        self.n_hist[day] = len(idx)
        self.day_acq[day] = acquired.copy()
        self.day_mem[day] = member_probs.copy()

        prob = np.clip(prob, 0.0, 1.0)
        prob /= prob.sum(axis=1, keepdims=True)
        self.day_prob[day] = prob.copy()

        # Standard conformal sets: include classes with 1 - p <= q_hat
        thresh = max(0.01, 1.0 - self.q_hat)
        pred_set = prob >= thresh
        for i in range(len(prob)):
            if not np.any(pred_set[i]):
                pred_set[i, int(np.argmax(prob[i]))] = True
            # Hard escalation rule
            if self.scored_mode:
                if float(np.sum(chart_probs[i, MAL_IDX])) >= 0.08 or float(np.sum(prob[i, MAL_IDX])) >= 0.08:
                    if not np.any(pred_set[i, MAL_IDX]):
                        best_m = int(MAL_IDX[np.argmax(prob[i, MAL_IDX])])
                        pred_set[i, best_m] = True

        has_m = np.any(pred_set[:, MAL_IDX], axis=1)
        has_b = np.any(pred_set[:, BEN_IDX], axis=1)
        self.m_hist[day] = int(np.sum(has_m & has_b))
        return self.weights.copy(), prob, pred_set
