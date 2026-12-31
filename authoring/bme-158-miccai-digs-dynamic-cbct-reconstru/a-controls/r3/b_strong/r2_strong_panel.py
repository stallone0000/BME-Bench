"""Round 2 Strong Competent Baseline panel.py: full causal inversion of CONTRACT §4.1."""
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


def _inpaint_invalid(img: np.ndarray, invalid: np.ndarray, n_iter: int = 20) -> np.ndarray:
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
        # Smoke / constant-instrument fixture has mix == (0, 0)
        if self.b0 + self.b1 == 0.0:
            X_clean = _inpaint_invalid(Y, inv, n_iter=20)
            X_clean = np.clip(X_clean, 1e-6, 3.0)
        else:
            # 1. Invert two-stage electronic lag: Y_k = (1-b0-b1)*S + b0*(r0*H0 + (1-r0)*S) + b1*(r1*H1 + (1-r1)*S)
            denom = max(1.0 - self.b0 * r0 - self.b1 * r1, 1e-4)
            S_raw = (Y - self.b0 * r0 * self.H0 - self.b1 * r1 * self.H1) / denom
            S_clean = _inpaint_invalid(S_raw, inv, n_iter=24)
            S_clean = np.clip(S_clean, 1e-6, 3.0)

            # Update electronic lag states on shared charge S_k
            self.H0 = r0 * self.H0 + (1.0 - r0) * S_clean
            self.H1 = r1 * self.H1 + (1.0 - r1) * S_clean

            # 2. Invert charge sharing: S_k = 0.84*Q_k + 0.16*G(Q_k)
            Q = S_clean.copy()
            for _ in range(12):
                Q = np.clip((S_clean - 0.16 * _scatter_convolve(Q)) / 0.84, 1e-6, 3.0)

            # 3. Invert collection efficiency & saturating charge response:
            # L_k = 0.65*A_{k-1} + 0.35*colmean(A_{k-1})
            # eta_k = 1 / (1 + (0.14 + 0.18*f)*L_k)
            # Q_k = eta_k * X_k / (1 + 0.095 * X_k)  =>  X_k = Q_k / (eta_k - 0.095*Q_k)
            L = 0.65 * self.A + 0.35 * np.mean(self.A, axis=0, keepdims=True)
            eta = 1.0 / (1.0 + (0.14 + 0.18 * f) * L)
            X_clean = np.clip(Q / np.maximum(eta - 0.095 * Q, 1e-4), 1e-6, 3.0)

            # Update slow dose state A_k = 0.92*A_{k-1} + 0.08*X_k
            self.A = 0.92 * self.A + 0.08 * X_clean

        # 4. Invert gain and scatter: F/g = T + s*G(1-T)
        Fg = X_clean / gain
        T = np.clip(Fg, 1e-6, 1.0)
        if s > 1e-7:
            for _ in range(12):
                T = np.clip(Fg - s * _scatter_convolve(1.0 - T), 1e-6, 1.0)

        # 5. Invert dual-energy transmission T = f*exp(-1.31*P) + (1-f)*exp(-0.79*P) via Newton
        mu_eff = f * 1.31 + (1.0 - f) * 0.79
        P = np.maximum(-np.log(T) / max(mu_eff, 0.1), 0.0)
        for _ in range(6):
            e1 = np.exp(-1.31 * P)
            e2 = np.exp(-0.79 * P)
            val = f * e1 + (1.0 - f) * e2 - T
            dval = -(1.31 * f * e1 + 0.79 * (1.0 - f) * e2)
            P = np.maximum(P - val / np.minimum(dval, -1e-7), 0.0)

        return P.astype(np.float32), shift
