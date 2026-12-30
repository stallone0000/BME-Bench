# Calibration and nonlinear 5-channel cross-modal review feature extraction.
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

MALIGNANT_IDX = np.array([1, 2, 4], dtype=np.int64)


def search_weights(val_preds, labels):
    """Strictly convex regularized simplex log-loss calibration with exact KKT polish."""
    selected = np.asarray(val_preds[:, np.arange(len(labels)), labels], dtype=np.float64)
    selected = selected / np.maximum(selected.max(axis=0), 1e-300)
    m = len(selected)

    def evaluate(w):
        p = w @ selected
        return (
            float(-np.log(p).mean() + 0.06 * (w @ w)),
            0.12 * w - (selected / p).mean(axis=1),
        )

    res = minimize(
        evaluate,
        np.full(m, 1.0 / m, dtype=np.float64),
        jac=True,
        method="SLSQP",
        constraints={
            "type": "eq",
            "fun": lambda x: x.sum() - 1.0,
            "jac": lambda x: np.ones(m, dtype=np.float64),
        },
        bounds=[(0.0, 1.0)] * m,
        options={"ftol": 1e-14, "maxiter": 200},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w /= w.sum()

    # Exact 1D pairwise simplex KKT polish for boundary/ill-conditioned faces.
    for _ in range(1500):
        _, g = evaluate(w)
        if float(w @ g - g.min()) <= 1e-10:
            break
        recv = int(np.argmin(g))
        give = int(np.argmax(np.where(w > 0.0, g, -np.inf)))
        lim = float(w[give])
        if lim <= 0.0 or recv == give:
            break
        rem = w.copy()
        rem[[give, recv]] = 0.0
        base = rem @ selected
        donor, recip = selected[give], selected[recv]
        diff = recip - donor

        def dphi(step):
            mix = base + (lim - step) * donor + (w[recv] + step) * recip
            return float(0.12 * (w[recv] - lim + 2.0 * step) - (diff / mix).mean())

        if dphi(lim) <= 0.0:
            step = lim
        else:
            lo, hi = 0.0, lim
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                if dphi(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            step = 0.5 * (lo + hi)
        w[give] -= step
        w[recv] += step

    w = np.clip(w, 0.0, 1.0)
    return w / w.sum()


def build_audit_blocks(probability, attribution, mass):
    """Build standardized base channels, nonlinear full-population targets, and linear surrogates."""
    n = len(mass)
    risk = probability[:, MALIGNANT_IDX].sum(axis=1)
    order = np.argsort(risk, kind="mergesort")
    cm = np.cumsum(mass[order])
    knots = np.array(
        [risk[order[min(int(np.searchsorted(cm, j / 6.0, side="left")), n - 1)]] for j in range(1, 6)],
        dtype=np.float64,
    )
    mu_r = float(mass @ risk)
    sd_r = float(np.sqrt(mass @ ((risk - mu_r) ** 2)))
    h = max(1e-4, 0.08 * sd_r)
    tail = expit((risk[:, None] - knots[None, :]) / h)

    def standardize(Z):
        mu = mass @ Z
        sig = np.maximum(1e-5, np.sqrt(mass @ ((Z - mu[None, :]) ** 2)))
        return (Z - mu[None, :]) / sig[None, :]

    Qs = standardize(probability)
    Rs = standardize(tail)
    Ss = standardize(attribution[:, :6])
    Cs = standardize(attribution[:, 6:])
    rs = (risk - mu_r) / max(1e-5, sd_r)
    Es = np.concatenate((Ss, Cs), axis=1)

    t_Q2 = mass @ (Qs * Qs)
    t_R2 = mass @ (Rs * Rs)
    t_S2 = mass @ (Ss * Ss)
    t_C2 = mass @ (Cs * Cs)
    t_SC = (Ss * mass[:, None]).T @ Cs
    t_rE = (rs * mass) @ Es

    B1 = np.hstack((Qs, Qs * Qs - t_Q2[None, :])) / np.sqrt(12.0)
    B2 = np.hstack((Rs, Rs * Rs - t_R2[None, :])) / np.sqrt(10.0)
    B3 = np.hstack((Ss, Ss * Ss - t_S2[None, :])) / np.sqrt(12.0)
    B4 = np.hstack((Cs, Cs * Cs - t_C2[None, :])) / np.sqrt(16.0)
    SC_flat = (Ss[:, :, None] * Cs[:, None, :]).reshape(n, 48) - t_SC.reshape(1, 48)
    rE_flat = rs[:, None] * Es - t_rE[None, :]
    B5 = np.hstack((SC_flat, rE_flat)) / np.sqrt(62.0)

    return {
        "Qs": Qs,
        "Rs": Rs,
        "Ss": Ss,
        "Cs": Cs,
        "rs": rs,
        "Es": Es,
        "t_Q2": t_Q2,
        "t_R2": t_R2,
        "t_S2": t_S2,
        "t_C2": t_C2,
        "t_SC": t_SC,
        "t_rE": t_rE,
        "B_lin": (B1, B2, B3, B4, B5),
    }


def eval_5blocks_nonlinear(info, v):
    """Exact nonlinear 5-channel RMS errors with central variances/covariances at reduced mean v@Z."""
    Qs, Rs, Ss, Cs, rs, Es = (
        info["Qs"],
        info["Rs"],
        info["Ss"],
        info["Cs"],
        info["rs"],
        info["Es"],
    )
    mQ = v @ Qs
    vQ = v @ (Qs * Qs) - mQ * mQ - info["t_Q2"]
    e1 = np.sqrt((np.dot(mQ, mQ) + np.dot(vQ, vQ)) / 12.0)

    mR = v @ Rs
    vR = v @ (Rs * Rs) - mR * mR - info["t_R2"]
    e2 = np.sqrt((np.dot(mR, mR) + np.dot(vR, vR)) / 10.0)

    mS = v @ Ss
    vS = v @ (Ss * Ss) - mS * mS - info["t_S2"]
    e3 = np.sqrt((np.dot(mS, mS) + np.dot(vS, vS)) / 12.0)

    mC = v @ Cs
    vC = v @ (Cs * Cs) - mC * mC - info["t_C2"]
    e4 = np.sqrt((np.dot(mC, mC) + np.dot(vC, vC)) / 16.0)

    mr = float(v @ rs)
    mE = v @ Es
    covSC = (Ss * v[:, None]).T @ Cs - np.outer(mS, mC) - info["t_SC"]
    covrE = (rs * v) @ Es - mr * mE - info["t_rE"]
    e5 = np.sqrt((float(np.sum(covSC * covSC)) + float(np.dot(covrE, covrE))) / 62.0)
    return np.array([e1, e2, e3, e4, e5], dtype=np.float64)
