"""Control 4 (strong-competent-baseline) panel.py: full robust online panel calibration."""
import numpy as np


def _scatter_convolve(arr: np.ndarray) -> np.ndarray:
    idx = np.arange(-4, 5, dtype=np.float64)
    w = np.exp(-(idx**2) / 8.0)
    w /= np.sum(w)
    xp = np.pad(arr, ((4, 4), (0, 0)), mode="reflect")
    tmp = np.zeros_like(arr, dtype=np.float64)
    for k in range(9):
        tmp += w[k] * xp[k : k + arr.shape[0], :]
    tp = np.pad(tmp, ((0, 0), (4, 4)), mode="reflect")
    out = np.zeros_like(arr, dtype=np.float64)
    for k in range(9):
        out += w[k] * tp[:, k : k + arr.shape[1]]
    return out


def _inpaint_invalid(img: np.ndarray, invalid: np.ndarray, n_iter: int = 12) -> np.ndarray:
    out = img.astype(np.float64).copy()
    if not np.any(invalid):
        return out
    valid = ~invalid
    fill_val = float(np.median(out[valid])) if np.any(valid) else 0.5
    out[invalid] = fill_val
    for _ in range(n_iter):
        p = np.pad(out, 1, mode="edge")
        nb = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        out[invalid] = nb[invalid]
    return out


class PanelStream:
    def __init__(self, mix):
        self.mix = np.asarray(mix, dtype=np.float64).reshape(2)
        self.b0 = float(self.mix[0])
        self.b1 = float(self.mix[1])
        self.H0 = None
        self.H1 = None
        j = np.arange(8, dtype=np.float64)
        self.A = np.stack([np.cos(j * np.pi / 8.0), np.sin(j * np.pi / 8.0)], axis=-1)

    def _estimate_shift(self, gauge: np.ndarray) -> np.ndarray:
        y = np.asarray(gauge, dtype=np.float64).reshape(8)
        # Leave-one-out OLS: exact rejection of up to 1 arbitrary outlier
        best_err = float("inf")
        best_d = np.zeros(2, dtype=np.float64)
        for drop in range(8):
            mask = np.ones(8, dtype=bool)
            mask[drop] = False
            A_sub = self.A[mask]
            y_sub = y[mask]
            d_hat, _, _, _ = np.linalg.lstsq(A_sub, y_sub, rcond=None)
            res = y_sub - A_sub @ d_hat
            err = float(np.sum(res * res))
            if err < best_err:
                best_err = err
                best_d = d_hat
        return np.clip(best_d, -16.0, 16.0).astype(np.float32)

    def _estimate_gain(self, monitor: np.ndarray) -> float:
        m = np.asarray(monitor, dtype=np.float64).reshape(7)
        med = float(np.median(m))
        # Drop single farthest outlier and average remaining 6
        drop = int(np.argmax(np.abs(m - med)))
        mask = np.ones(7, dtype=bool)
        mask[drop] = False
        g = float(np.mean(m[mask]))
        return max(g, 1e-4)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        proj = np.asarray(projections, dtype=np.float64)
        inv = np.asarray(invalid, dtype=bool)
        H, W = proj.shape
        if self.H0 is None:
            self.H0 = np.zeros((H, W), dtype=np.float64)
            self.H1 = np.zeros((H, W), dtype=np.float64)

        shift = self._estimate_shift(gauge)
        gain = self._estimate_gain(monitor)
        f = float(soft)
        s = float(scatter)
        r0 = float(retain[0])
        r1 = float(retain[1])

        # Invert -log to intensity Y_k
        Y = np.exp(-np.clip(proj, -2.0, 15.0))
        # Invert 2-stage lag on valid pixels
        denom = max(1.0 - self.b0 * r0 - self.b1 * r1, 1e-4)
        X_raw = (Y - self.b0 * r0 * self.H0 - self.b1 * r1 * self.H1) / denom
        X_clean = _inpaint_invalid(X_raw, inv, n_iter=16)
        X_clean = np.clip(X_clean, 1e-5, 2.5)

        # Update lag histories using clean estimated X_k
        self.H0 = r0 * self.H0 + (1.0 - r0) * X_clean
        self.H1 = r1 * self.H1 + (1.0 - r1) * X_clean

        # Invert gain + scatter via fixed-point iteration: T = F/g - s*G(1-T)
        Fg = X_clean / gain
        T = np.clip(Fg, 1e-5, 1.0)
        if s > 1e-7:
            for _ in range(10):
                T = np.clip(Fg - s * _scatter_convolve(1.0 - T), 1e-5, 1.0)

        # Invert dual-energy transmission T = f*exp(-1.31*P) + (1-f)*exp(-0.79*P) via Newton
        mu_eff = f * 1.31 + (1.0 - f) * 0.79
        P = np.maximum(-np.log(T) / max(mu_eff, 0.1), 0.0)
        for _ in range(6):
            e1 = np.exp(-1.31 * P)
            e2 = np.exp(-0.79 * P)
            val = f * e1 + (1.0 - f) * e2 - T
            dval = -(1.31 * f * e1 + 0.79 * (1.0 - f) * e2)
            P = np.maximum(P - val / np.minimum(dval, -1e-7), 0.0)

        return P.astype(np.float32), shift
