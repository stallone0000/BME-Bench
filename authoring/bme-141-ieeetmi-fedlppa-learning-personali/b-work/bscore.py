"""Independent reference implementation of the scored objective and metrics (Role B)."""
import numpy as np
from scipy.special import expit

PRI, SEC = 0.78, 0.22


def radii(case, G):
    loc = case['local']
    rem = case['remote']
    coef = loc + (rem - loc) * G
    return case['base'][None] + np.einsum('hjk,nak->hnaj', coef, case['x'])


def prepare(case):
    lab = case['labels']
    n, a, _, r = lab.shape
    rr = np.arange(r) + 0.5
    V1 = radii(case, np.ones((2, 2, 13)))
    p = expit((V1[..., None] - rr) / 1.25)
    s = PRI * p[0] + SEC * p[1]
    Y = (s > 0.5).astype(np.float64)
    obs = lab >= 0
    Y = np.where(obs, lab.astype(np.float64), Y)
    L = int(obs.sum())
    M = n * a * 2
    w = np.where(obs, 1.0 / L, 0.055 / M)
    return dict(Y=Y, w=w, rr=rr)


def objective(case, G, prep=None):
    if prep is None:
        prep = prepare(case)
    Y, w, rr = prep['Y'], prep['w'], prep['rr']
    V = radii(case, G)
    Z = (V[..., None] - rr) / 1.25
    loss = 0.5 * np.sum(w[None] * (np.logaddexp(0.0, Z) - Y[None] * Z))
    reg = 0.012 * np.sum((G - 0.6) ** 2)
    dv = V[0] - V[1]
    rim = 0.02 * np.mean(dv ** 2)
    gV = 0.5 * np.sum(w[None] * (expit(Z) - Y[None]), axis=-1) / 1.25
    cnt = dv.size
    gV[0] += 0.04 * dv / cnt
    gV[1] -= 0.04 * dv / cnt
    delta = case['remote'] - case['local']
    gG = delta * np.einsum('hnaj,nak->hjk', gV, case['x']) + 0.024 * (G - 0.6)
    return loss + reg + rim, gG


def kkt(case, W, prep=None):
    _, g = objective(case, W, prep)
    return float(np.max(np.abs(W - np.clip(W - g, 0.0, 1.0))))


def final_radius(case, W, D):
    V = radii(case, W)
    return PRI * V[0] + SEC * V[1] + D


def constraint_violation(case, P, tol=1e-8):
    """Return dict of max violations (positive = violated beyond tol)."""
    lab = case['labels']
    n, a, _, r = lab.shape
    rr = np.arange(r) + 0.5
    out = {}
    out['range'] = float(max(np.max(1.0 - P), np.max(P - (r - 1.0))))
    out['nest'] = float(np.max(P[..., 1] + 2.0 - P[..., 0]))
    Pq = P[..., None]  # n,a,2,1
    inner = np.where(lab == 1, (rr + 0.05) - Pq, -np.inf)
    outer = np.where(lab == 0, Pq - (rr - 0.05), -np.inf)
    out['marks'] = float(max(np.max(inner), np.max(outer)))
    out['ok'] = bool(out['range'] <= tol and out['nest'] <= tol and out['marks'] <= tol)
    return out


def eye_metrics(P, T, D):
    """P,T,D: (N,A,2). Return (N,5) costs: disc, cup, tail, rim, disp."""
    n, a, _ = P.shape
    res = np.zeros((n, 5))
    P2, T2 = P ** 2, T ** 2
    for j in range(2):
        res[:, j] = np.sum(np.abs(P2[..., j] - T2[..., j]), 1) / np.sum(P2[..., j] + T2[..., j], 1)
    E = P - T
    absE = np.sort(np.abs(E).reshape(n, -1), axis=1)
    m = absE.shape[1]
    pos = 0.95 * (m - 1)
    lo = int(np.floor(pos))
    hi = min(lo + 1, m - 1)
    frac = pos - lo
    res[:, 2] = absE[:, lo] + (absE[:, hi] - absE[:, lo]) * frac
    res[:, 3] = np.sqrt(np.mean((E[..., 0] - E[..., 1]) ** 2, 1))
    res[:, 4] = np.sqrt(np.mean(D.reshape(n, -1) ** 2, 1))
    return res


METRICS = ['disc_dice', 'cup_dice', 'tail', 'rim', 'disp']
POOLED_MAX = np.array([0.00240, 0.00465, 0.225, 0.120, 1.685])
REGIME_MAX = np.array([0.00312, 0.00673, 0.301, 0.160, 1.760])
