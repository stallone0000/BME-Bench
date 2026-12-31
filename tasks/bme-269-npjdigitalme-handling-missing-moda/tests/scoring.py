"""Reference calibration and the five paired errors (Role B, independent)."""
import numpy as np

U = np.array([12.0, 36.0, 60.0])
W8 = np.array([1.0, 0.0, -1.0])


def _risk_parts(a, v, t):
    """Return per-row log D(i,a,v) and weighted mean of v over risk set."""
    order = np.argsort(-t, kind="stable")
    ts = t[order]; vs = v[order]
    av = a * vs
    mx = av.max()
    e = np.exp(av - mx)
    cs = np.cumsum(e); cv = np.cumsum(e * vs)
    # risk set of i: all j with t[j] >= t[i]  -> last index in sorted desc with ts >= t_i
    last = np.searchsorted(-ts, -ts, side="right") - 1
    logD = np.log(cs[last]) + mx
    mv = cv[last] / cs[last]
    out_logD = np.empty_like(logD); out_mv = np.empty_like(mv)
    out_logD[order] = logD; out_mv[order] = mv
    return out_logD, out_mv


def loss_L(a, v, labels):
    t = labels[:, 1]; d = labels[:, 0] == 1
    logD, _ = _risk_parts(a, v, t)
    return float(np.mean(logD[d] - a * v[d]))


def dloss(a, v, labels):
    t = labels[:, 1]; d = labels[:, 0] == 1
    _, mv = _risk_parts(a, v, t)
    return float(np.mean(mv[d] - v[d]))


def calibrate(score, labels):
    v = np.asarray(score, float); lab = np.asarray(labels, float)
    lo, hi = 0.25, 2.0
    if dloss(lo, v, lab) >= 0:
        b = lo
    elif dloss(hi, v, lab) <= 0:
        b = hi
    else:
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if dloss(mid, v, lab) >= 0:
                hi = mid
            else:
                lo = mid
            if hi - lo < 1e-14:
                break
        b = 0.5 * (lo + hi)
    t = lab[:, 1]; d = lab[:, 0] == 1
    logD, _ = _risk_parts(b, v, t)
    inv = np.exp(-logD)
    h = np.array([inv[d & (t <= u)].sum() for u in U])
    return b, h


def surv(s, b, h):
    return np.exp(-np.outer(np.exp(b * s), h))


def errors(y, z, fault, focal, s, r, b, h, B, H, score_fn, nh):
    obs = ~np.isnan(z)
    ad = np.abs(y - z)
    pres = obs & ~fault & ~focal
    e1 = float(ad[pres].mean())
    e2 = float(ad[fault].mean())
    e3 = float(ad[focal].mean())
    se, re = s[nh:], r[nh:]
    e = surv(se, b, h) - surv(re, B, H)
    e4 = float(np.mean(np.abs(e) + np.maximum(W8[None] * e, 0.0)))
    ye, ze = y[nh:], z[nh:]
    oe = obs[nh:]
    wm = []
    for m in range(3):
        other = np.delete(oe, m, axis=1).reshape(len(oe), -1).any(1)
        elig = oe[:, m].any(1) & other
        yy = ye[elig].copy(); zz = ze[elig].copy()
        yy[:, m] = np.nan; zz[:, m] = np.nan
        sm = score_fn(yy); rm = score_fn(zz)
        wm.append(float(np.mean(np.abs(b * (se[elig] - sm) - B * (re[elig] - rm)))))
    e5 = float(np.mean(wm))
    return [e1, e2, e3, e4, e5]
