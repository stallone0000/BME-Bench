"""Wrong Control 4: Strong Competent Classical Baseline.
PCHIP gap interpolation + global cadence/phase search + sliding-window Kabsch SO(3)
mount alignment + Savitzky-Golay denoising + gravity norm projection + blended reconciliation.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

DT = 0.01
G_MAG = 9.81


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _kabsch(X, Y):
    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def _pchip_fill(X):
    T, C = X.shape
    idx = np.arange(T)
    out = np.empty_like(X, dtype=np.float64)
    for j in range(C):
        y = X[:, j]
        ok = np.isfinite(y)
        if ok.all():
            out[:, j] = y
        elif ok.sum() >= 4:
            f = PchipInterpolator(idx[ok], y[ok], extrapolate=False)
            v = f(idx)
            first, last = idx[ok][0], idx[ok][-1]
            v[:first] = y[first]
            v[last + 1:] = y[last]
            out[:, j] = v
        elif ok.any():
            out[:, j] = np.interp(idx, idx[ok], y[ok])
        else:
            out[:, j] = 0.0
    return out


def restore_impl(self, stride, walk):
    stride = np.asarray(stride, dtype=np.float64)
    walk = np.asarray(walk, dtype=np.float64)
    T = len(walk)
    w_fill = _pchip_fill(walk)

    def inv_feat(arr):
        feats = []
        for s in range(4):
            L = arr[:, 9*s+3:9*s+6]
            W = arr[:, 9*s+6:9*s+9]
            feats.append(np.linalg.norm(L - np.mean(L, axis=0), axis=-1))
            feats.append(np.linalg.norm(W - np.mean(W, axis=0), axis=-1) * 3.0)
        return np.column_stack(feats)

    fs = inv_feat(stride)
    fw = inv_feat(w_fill)
    fs_n = (fs - fs.mean(0)) / (fs.std(0) + 1e-6)
    fw_n = (fw - fw.mean(0)) / (fw.std(0) + 1e-6)

    best_sc, best_rate, best_phi0 = -1e18, 1.0, 0.0
    t_idx = np.arange(T) * DT
    for rate in np.linspace(0.55, 1.55, 51):
        for phi0 in np.linspace(0.0, 1.0, 25, endpoint=False):
            i0 = np.floor(((phi0 + t_idx * rate) % 1.0) * 100.0).astype(int) % 100
            sc = float(np.sum(fw_n * fs_n[i0]))
            if sc > best_sc:
                best_sc, best_rate, best_phi0 = sc, rate, phi0

    ph_est = (best_phi0 + t_idx * best_rate) % 1.0
    idx_s = ph_est * 100.0
    i0 = np.floor(idx_s).astype(int) % 100
    i1 = (i0 + 1) % 100
    frac = (idx_s - np.floor(idx_s))[:, None]
    stride_w = (1.0 - frac) * stride[i0] + frac * stride[i1]

    out = np.zeros_like(w_fill)
    win = 150
    knots = np.arange(0, T, 25)
    for s in range(4):
        A_m = w_fill[:, 9*s:9*s+3]
        L_m = w_fill[:, 9*s+3:9*s+6]
        W_m = w_fill[:, 9*s+6:9*s+9]
        G_m = A_m - L_m

        A_r = stride_w[:, 9*s:9*s+3]
        L_r = stride_w[:, 9*s+3:9*s+6]
        W_r = stride_w[:, 9*s+6:9*s+9] * best_rate
        G_r = A_r - L_r

        L_mc = L_m - L_m.mean(0) + L_r.mean(0)
        W_mc = W_m - W_m.mean(0) + W_r.mean(0)

        Rs = []
        for k in knots:
            lo = max(0, k - win // 2)
            hi = min(T, k + win // 2)
            X = np.vstack([G_m[lo:hi] / 3.0, L_mc[lo:hi], W_mc[lo:hi] * 2.0])
            Y = np.vstack([G_r[lo:hi] / 3.0, L_r[lo:hi], W_r[lo:hi] * 2.0])
            Rs.append(_kabsch(X, Y))

        L_u = np.zeros_like(L_m)
        W_u = np.zeros_like(W_m)
        A_u = np.zeros_like(A_m)
        for t in range(T):
            pos = t / 25.0
            k0 = min(int(pos), len(Rs) - 1)
            k1 = min(k0 + 1, len(Rs) - 1)
            al = pos - k0
            Rm = (1.0 - al) * Rs[k0] + al * Rs[k1]
            U, _, Vt = np.linalg.svd(Rm)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1.0
                R = U @ Vt
            L_u[t] = R @ L_mc[t]
            W_u[t] = R @ W_mc[t]
            A_u[t] = L_u[t] + R @ G_m[t]

        if T >= 9:
            for j in range(3):
                L_u[:, j] = savgol_filter(L_u[:, j], 9, 3)
                W_u[:, j] = savgol_filter(W_u[:, j], 9, 3)
                A_u[:, j] = savgol_filter(A_u[:, j], 9, 3)

        G_u = A_u - L_u
        n = np.linalg.norm(G_u, axis=-1, keepdims=True)
        G_u = np.where(n > 1e-8, G_u * (G_MAG / np.maximum(n, 1e-8)), np.array([0.0, 0.0, G_MAG]))
        out[:, 9*s:9*s+3] = np.clip(L_u + G_u, -200.0, 200.0)
        out[:, 9*s+3:9*s+6] = np.clip(L_u, -200.0, 200.0)
        out[:, 9*s+6:9*s+9] = np.clip(W_u, -200.0, 200.0)
    return out


def reconcile_impl(self, heads):
    pb = _softmax(heads["binary"])
    pc = _softmax(heads["coarse"])
    pf = _softmax(heads["fine"])
    out_f = np.zeros_like(pf)
    for w in range(len(pf)):
        p_h = (pb[w, 0] + pc[w, 0] + pf[w, 0]) / 3.0
        p_path = 1.0 - p_h
        c_no = pc[w, 1] + pc[w, 2]
        f_n = pf[w, 1:5].sum()
        f_o = pf[w, 5:8].sum()
        f_no = f_n + f_o
        r_n = 0.5 * (pc[w, 1] / max(c_no, 1e-12) + f_n / max(f_no, 1e-12))
        p_n = p_path * r_n
        p_o = p_path * (1.0 - r_n)
        f = np.zeros(8, dtype=np.float64)
        f[0] = p_h
        f[1:5] = p_n * (pf[w, 1:5] / max(f_n, 1e-12) if f_n > 1e-12 else 0.25)
        f[5:8] = p_o * (pf[w, 5:8] / max(f_o, 1e-12) if f_o > 1e-12 else 1.0 / 3.0)
        f = np.clip(f, 0.0, 1.0)
        f /= f.sum()
        out_f[w] = f
    out_c = np.column_stack([out_f[:, 0], out_f[:, 1:5].sum(-1), out_f[:, 5:8].sum(-1)])
    out_b = np.column_stack([out_c[:, 0], out_c[:, 1] + out_c[:, 2]])
    return out_b, out_c, out_f
