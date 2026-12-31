#!/usr/bin/env bash
# Control 4: Strong competent classical baseline (IRLS Tukey beacon spline + multi-lag Butterworth Ridge regression)
python3 - <<'PY'
import pathlib

f = pathlib.Path("/workspace/frames.py")
f_raw = f.read_text()
prefix_f = f_raw[:f_raw.rfind("def synchronize(")]
new_f = prefix_f + '''def synchronize(x, stamps, lab, forces):
    """Competent beacon-only IRLS Tukey-biweight smooth spline synchronizer."""
    n = len(x)
    idx = np.arange(n, dtype=float)
    u = np.linspace(-1.0, 1.0, n)
    B = np.column_stack([
        np.ones(n), u, u**2, u**3,
        np.sin(np.pi * u), np.cos(np.pi * u),
        np.sin(2.0 * np.pi * u), np.cos(2.0 * np.pi * u),
    ])
    reg = np.diag([1e-6, 1e-4, 1e-3, 1e-2, 1e-2, 1e-2, 5e-2, 5e-2])
    out = np.zeros((n, 2), dtype=float)
    for j in range(2):
        ok = np.isfinite(stamps[:, j])
        if ok.sum() < 4:
            out[:, j] = idx
            continue
        y = stamps[ok, j] - idx[ok]
        Bo = B[ok]
        w = np.ones_like(y)
        coef = np.zeros(B.shape[1])
        for _ in range(12):
            Bw = Bo * w[:, None]
            coef = np.linalg.solve(Bw.T @ Bo + reg, Bw.T @ y)
            res = y - Bo @ coef
            s = max(1.4826 * np.median(np.abs(res)), 0.35)
            z = np.abs(res) / (2.5 * s)
            w = np.where(z < 1.0, (1.0 - z * z) ** 2, 1e-4)
        off = np.clip(B @ coef, -24.5, 24.5)
        t_est = idx + off
        dt = np.clip(np.diff(t_est), 0.76, 1.24)
        t_est = np.concatenate([[t_est[0]], t_est[0] + np.cumsum(dt)])
        out[:, j] = np.clip(t_est, idx - 24.9, idx + 24.9)
    return out
'''
f.write_text(new_f)

g = pathlib.Path("/workspace/gait.py")
g_raw = g.read_text()
prefix_g = g_raw[:g_raw.rfind("def reconstruct(")]
new_g = prefix_g + '''def reconstruct(aligned, prior, lab, forces, lab_prior):
    """Competent multi-lag Butterworth Ridge regressor with physical projection."""
    from scipy import signal

    def make_feats(arr, pr):
        n = len(arr)
        f = arr.reshape(n, 18)
        b, a = signal.butter(3, 10.0 / 50.0)
        padlen = min(3 * max(len(a), len(b)), n - 1)
        f_lp = signal.filtfilt(b, a, f, axis=0, padlen=padlen)
        p_lp = signal.filtfilt(b, a, pr, axis=0, padlen=padlen)
        base = np.hstack([f_lp, p_lp, p_lp.sum(1, keepdims=True), p_lp[:, :1] - p_lp[:, 1:]])
        cols = [np.ones((n, 1))]
        for lag in [-4, -2, 0, 2, 4]:
            if lag < 0:
                c = np.vstack([np.repeat(base[:1], -lag, 0), base[: n + lag]])
            elif lag > 0:
                c = np.vstack([base[lag:], np.repeat(base[-1:], lag, 0)])
            else:
                c = base
            cols.append(c)
        return np.hstack(cols)

    Fl = make_feats(lab, lab_prior)
    Ff = make_feats(aligned, prior)
    mu = Fl.mean(0)
    sd = Fl.std(0)
    sd[sd < 1e-6] = 1.0
    mu[0] = 0.0
    sd[0] = 1.0
    Xl = (Fl - mu) / sd
    Xf = (Ff - mu) / sd
    lam = 20.0 * np.eye(Xl.shape[1])
    lam[0, 0] = 1e-6
    W = np.linalg.solve(Xl.T @ Xl + lam, Xl.T @ forces)
    P = Xf @ W
    b, a = signal.butter(3, 8.0 / 50.0)
    padlen = min(3 * max(len(a), len(b)), len(P) - 1)
    P = signal.filtfilt(b, a, P, axis=0, padlen=padlen)
    P = np.maximum(P, 0.0)
    s = P.sum(axis=1)
    lo = s < 0.46
    if np.any(lo):
        P[lo] += ((0.46 - s[lo]) / 2.0)[:, None]
    hi = s > 1.64
    if np.any(hi):
        P[hi] *= (1.64 / s[hi])[:, None]
    return P - prior
'''
g.write_text(new_g)
PY
