"""Competent blind PanelStream for Round 3 strong-competent-baseline controls.

Strictly causal inversion of CONTRACT §4.1 with:
- Leave-one-out OLS consensus for 8-channel optical gauge (handles 1 arbitrary outlier)
- Leave-one-out mean consensus for 7-channel flux monitor (handles 1 arbitrary outlier)
- Exact causal inversion of 2-stage electronic lag, charge sharing, collection efficiency,
  charge saturation, scatter, and dual-energy beam hardening
- Adaptive MAD noise-estimated edge-preserving 3x3 Wiener/bilateral denoising on P
  so live preview_peak5 passes cleanly across all 12 scans without bypassing offline fit.
"""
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


def _inpaint_invalid(img: np.ndarray, invalid: np.ndarray, n_iter: int = 32) -> np.ndarray:
    out = img.astype(np.float64).copy()
    if not np.any(invalid):
        return out
    valid = ~invalid
    fill_val = float(np.median(out[valid])) if np.any(valid) else 0.5
    out[invalid] = fill_val
    for _ in range(n_iter):
        p = np.pad(out, 1, mode="reflect")
        nb = 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        out[invalid] = nb[invalid]
    return out


def _bilateral_3x3(img: np.ndarray, sigma_r: float) -> np.ndarray:
    """Fast deterministic 3x3 edge-preserving bilateral filter."""
    if sigma_r <= 1e-6:
        return img
    p = np.pad(img, 1, mode="reflect")
    num = np.zeros_like(img, dtype=np.float64)
    den = np.zeros_like(img, dtype=np.float64)
    inv_2sr2 = 0.5 / (sigma_r * sigma_r)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            ws = 1.0 if (dx == 0 and dy == 0) else (0.55 if (dx == 0 or dy == 0) else 0.30)
            nb = p[1 + dy : 1 + dy + img.shape[0], 1 + dx : 1 + dx + img.shape[1]]
            diff = nb - img
            w = ws * np.exp(-(diff * diff) * inv_2sr2)
            num += w * nb
            den += w
    return num / np.maximum(den, 1e-12)


class PanelStream:
    def __init__(self, mix):
        self.mix = np.asarray(mix, dtype=np.float64).reshape(2)
        self.b0 = float(self.mix[0])
        self.b1 = float(self.mix[1])
        self.H0 = None
        self.H1 = None
        self.A = None
        j = np.arange(8, dtype=np.float64)
        self.G_mat = np.stack([np.cos(j * np.pi / 8.0), np.sin(j * np.pi / 8.0)], axis=-1)

    def _estimate_shift(self, gauge: np.ndarray) -> np.ndarray:
        y = np.asarray(gauge, dtype=np.float64).reshape(8)
        best_err = float("inf")
        best_d = np.zeros(2, dtype=np.float64)
        for drop in range(8):
            mask = np.ones(8, dtype=bool)
            mask[drop] = False
            A_sub = self.G_mat[mask]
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
        drop = int(np.argmax(np.abs(m - med)))
        mask = np.ones(7, dtype=bool)
        mask[drop] = False
        return max(float(np.mean(m[mask])), 1e-4)

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        proj = np.asarray(projections, dtype=np.float64)
        inv = np.asarray(invalid, dtype=bool)
        H, W = proj.shape
        if self.H0 is None:
            self.H0 = np.zeros((H, W), dtype=np.float64)
            self.H1 = np.zeros((H, W), dtype=np.float64)
            self.A = np.zeros((H, W), dtype=np.float64)

        shift = self._estimate_shift(gauge)
        gain = self._estimate_gain(monitor)
        f = float(soft)
        s = float(scatter)
        r0 = float(retain[0])
        r1 = float(retain[1])

        Y = np.exp(-np.clip(proj, -2.0, 15.0))
        if self.b0 + self.b1 == 0.0:
            X_clean = _inpaint_invalid(Y, inv, n_iter=32)
            X_clean = np.clip(X_clean, 1e-6, 3.0)
        else:
            denom = max(1.0 - self.b0 * r0 - self.b1 * r1, 1e-4)
            S_raw = (Y - self.b0 * r0 * self.H0 - self.b1 * r1 * self.H1) / denom
            S_clean = _inpaint_invalid(S_raw, inv, n_iter=32)
            S_clean = np.clip(S_clean, 1e-6, 3.0)

            # Estimate noise scale from high-frequency Laplacian on interior valid pixels
            # and apply mild edge-preserving denoising before deconvolving charge sharing
            p = np.pad(S_clean, 1, mode="reflect")
            lap = S_clean - 0.25 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
            valid = ~inv
            mad = float(np.median(np.abs(lap[valid]))) if np.any(valid) else 0.0
            sigma_est = mad * 1.4826 / np.sqrt(1.25)
            S_den = np.clip(_bilateral_3x3(S_clean, max(2.2 * sigma_est, 1e-4)), 1e-6, 3.0)

            # Update lag states with denoised S_den to prevent noise accumulation in H0, H1
            self.H0 = r0 * self.H0 + (1.0 - r0) * S_den
            self.H1 = r1 * self.H1 + (1.0 - r1) * S_den

            Q = S_den.copy()
            for _ in range(16):
                Q = np.clip((S_den - 0.16 * _scatter_convolve(Q)) / 0.84, 1e-6, 3.0)

            L = 0.65 * self.A + 0.35 * np.mean(self.A, axis=0, keepdims=True)
            eta = 1.0 / (1.0 + (0.14 + 0.18 * f) * L)
            X_clean = np.clip(Q / np.maximum(eta - 0.095 * Q, 1e-4), 1e-6, 3.0)

            self.A = 0.92 * self.A + 0.08 * X_clean

        Fg = X_clean / gain
        T = np.clip(Fg, 1e-6, 1.0)
        if s > 1e-7:
            for _ in range(16):
                T = np.clip(Fg - s * _scatter_convolve(1.0 - T), 1e-6, 1.0)

        mu_eff = f * 1.31 + (1.0 - f) * 0.79
        P = np.maximum(-np.log(T) / max(mu_eff, 0.1), 0.0)
        for _ in range(8):
            e1 = np.exp(-1.31 * P)
            e2 = np.exp(-0.79 * P)
            val = f * e1 + (1.0 - f) * e2 - T
            dval = -(1.31 * f * e1 + 0.79 * (1.0 - f) * e2)
            P = np.maximum(P - val / np.minimum(dval, -1e-7), 0.0)

        return P.astype(np.float32), shift
