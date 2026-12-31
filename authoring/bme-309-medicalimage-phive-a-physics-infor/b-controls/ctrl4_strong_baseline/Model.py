"""Control 4: Strong competent 2-step classical baseline.

Features:
- Subclasses core.Decoder properly
- Coarse-to-fine variable projection + damped Gauss-Newton for (f, d, p)
- Huber IRLS robust weighting against sparse gross outliers
- Global BIC selection across K in {3, 6, 9, 12}
- 2-step post-hoc tissue regression + 2D Gaussian spatial smoothing of (f, d, p, A, MM)
- Re-fit linear (A, MM, C) with weak ridge penalty around the 2-step spatial/tissue prior
- Laplace variance estimate for logvar
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter

from core import Decoder, L, N, P1, P2, SCALE, TIME, basis, spline_matrix

_BASIS_NP = basis()  # (512, 8) complex
_T_NP = TIME[:, None]


def _spec_and_derivs(f, d, p):
    """Return real cropped (114, 8) basis and its derivatives wrt (f, d, p)."""
    mod = np.exp((-d) * TIME + 1j * (p - 2.0 * math.pi * f * TIME))
    fid = _BASIS_NP * mod[:, None]  # (512, 8)
    spec_c = np.fft.fftshift(np.fft.fft(fid, axis=0), axes=0)[P1:P2, :]
    # Derivatives in time domain:
    # d/df -> (-2j*pi*t) * fid
    # d/dd -> (-t) * fid
    # d/dp -> (1j) * fid
    df_c = np.fft.fftshift(np.fft.fft(fid * (-2j * math.pi * _T_NP), axis=0), axes=0)[P1:P2, :]
    dd_c = np.fft.fftshift(np.fft.fft(fid * (-_T_NP), axis=0), axes=0)[P1:P2, :]
    dp_c = 1j * spec_c
    return spec_c.real, df_c.real, dd_c.real, dp_c.real


def _huber_weights(resid, sigma, c=2.5):
    u = np.abs(resid) / max(sigma, 1e-6)
    w = np.ones_like(u)
    mask = u > c
    w[mask] = c / u[mask]
    return w


class Encoder_Model(Decoder):
    def __init__(self, k=6):
        super().__init__(k)
        self.k = int(k)
        self._design_np = spline_matrix(self.k)  # (114, k)
        # Mild 2nd-difference curvature matrix on spline knots
        if self.k >= 3:
            D2 = np.zeros((self.k - 2, self.k), dtype=np.float64)
            for i in range(self.k - 2):
                D2[i, i] = 1.0
                D2[i, i + 1] = -2.0
                D2[i, i + 2] = 1.0
            self._D2 = D2
        else:
            self._D2 = np.zeros((0, self.k), dtype=np.float64)

    def _fit_voxel_varpro(self, yi, sig_i, f0, d0, p0, prior_mean=None, prior_prec=None, n_gn=5):
        k = self.k
        f, d, p = float(f0), float(d0), float(p0)
        w = np.ones(L, dtype=np.float64)
        inv_s2 = 1.0 / (sig_i * sig_i)

        # Prior matrix on linear params (8+k)
        p_lin = 8 + k
        P0 = np.zeros((p_lin, p_lin), dtype=np.float64)
        m0 = np.zeros(p_lin, dtype=np.float64)
        if prior_mean is not None and prior_prec is not None:
            P0[:8, :8] = np.diag(prior_prec)
            m0[:8] = prior_mean
        else:
            # Very weak stabilizing ridge
            P0[:7, :7] = np.diag(1.0 / ((SCALE * 2.5) ** 2))
            P0[7, 7] = 1.0 / (2.5 ** 2)
        P0[8:, 8:] = np.eye(k) * 1e-4 + (self._D2.T @ self._D2) * 1e-3

        for it in range(n_gn):
            S, dSf, dSd, dSp = _spec_and_derivs(f, d, p)
            X = np.hstack([S, self._design_np])  # (114, 8+k)
            ws = w * inv_s2
            Xw = X * ws[:, None]
            Hlin = X.T @ Xw + P0
            rhs = X.T @ (ws * yi) + P0 @ m0
            lin = np.linalg.solve(Hlin, rhs)
            lin[0] = np.clip(lin[0], 0.25, 6.0)
            lin[1:8] = np.clip(lin[1:8], 0.0, 6.0)
            lin[8:] = np.clip(lin[8:], -300.0, 300.0)

            resid = yi - X @ lin
            w = _huber_weights(resid, sig_i, c=2.5)
            ws = w * inv_s2

            # Gauss-Newton update for (f, d, p)
            Jf = dSf @ lin[:8]
            Jd = dSd @ lin[:8]
            Jp = dSp @ lin[:8]
            J = np.column_stack([Jf, Jd, Jp])  # (114, 3)
            # Project out linear subspace (variable projection approximation)
            H_nl = J.T @ (J * ws[:, None]) + np.diag([1e-3, 1e-4, 1e-2])
            g_nl = J.T @ (ws * resid)
            step = np.linalg.solve(H_nl, g_nl)
            f = float(np.clip(f + np.clip(step[0], -5.0, 5.0), -49.5, 49.5))
            d = float(np.clip(d + np.clip(step[1], -12.0, 12.0), 0.5, 109.0))
            p = float(np.clip(p + np.clip(step[2], -0.25, 0.25), -1.49, 1.49))

        # Final weighted linear solve & robust loss
        S, dSf, dSd, dSp = _spec_and_derivs(f, d, p)
        X = np.hstack([S, self._design_np])
        ws = w * inv_s2
        Hlin = X.T @ (X * ws[:, None]) + P0
        rhs = X.T @ (ws * yi) + P0 @ m0
        lin = np.linalg.solve(Hlin, rhs)
        lin[0] = np.clip(lin[0], 0.25, 6.0)
        lin[1:8] = np.clip(lin[1:8], 0.0, 6.0)
        lin[8:] = np.clip(lin[8:], -300.0, 300.0)
        resid = yi - X @ lin
        w = _huber_weights(resid, sig_i, c=2.5)
        # Huber loss for BIC
        u = np.abs(resid) / sig_i
        loss = float(np.sum(np.where(u <= 2.5, 0.5 * u * u, 2.5 * (u - 1.25))))
        # Full Gauss-Newton covariance for amplitude uncertainty
        Jfull = np.hstack([X, (dSf @ lin[:8])[:, None], (dSd @ lin[:8])[:, None], (dSp @ lin[:8])[:, None]])
        Pfull = np.zeros((p_lin + 3, p_lin + 3), dtype=np.float64)
        Pfull[:p_lin, :p_lin] = P0
        Pfull[p_lin:, p_lin:] = np.diag([1e-3, 1e-4, 1e-2])
        Hfull = Jfull.T @ (Jfull * (w * inv_s2)[:, None]) + Pfull
        cov = np.linalg.inv(Hfull)
        var7 = np.maximum(np.diag(cov)[:7], 1e-10)
        return lin, f, d, p, loss, var7

    def fit_pass1(self, y, sigma):
        """Pass 1: Robust per-voxel coarse grid + Gauss-Newton."""
        v = len(y)
        k = self.k
        f_grid = np.linspace(-38.0, 38.0, 21)
        p_grid = np.linspace(-1.25, 1.25, 11)
        d0 = 28.0
        grid_q = []
        for fv in f_grid:
            for pv in p_grid:
                S, _, _, _ = _spec_and_derivs(fv, d0, pv)
                X = np.hstack([S, self._design_np])
                Q, _ = np.linalg.qr(X, mode="reduced")
                grid_q.append((fv, pv, Q))

        z = np.zeros((v, 23), dtype=np.float64)
        logvar = np.zeros((v, 7), dtype=np.float64)
        total_loss = 0.0
        for i in range(v):
            yi = y[i]
            sig_i = float(sigma[i])
            # Robust median-clipped coarse search (clip extreme >8*sig spikes using local median)
            med = np.median(yi)
            mad = np.median(np.abs(yi - med)) + 1.0
            y_clip = np.clip(yi, med - 8.0 * mad, med + 8.0 * mad)
            best_rss = np.inf
            bf, bp = 0.0, 0.0
            for fv, pv, Q in grid_q:
                proj = Q @ (Q.T @ y_clip)
                rss = float(np.sum((y_clip - proj) ** 2))
                if rss < best_rss:
                    best_rss, bf, bp = rss, fv, pv
            lin, f, d, p, loss, var7 = self._fit_voxel_varpro(yi, sig_i, bf, d0, bp, n_gn=5)
            z[i, :8] = lin[:8]
            z[i, 8 : 8 + k] = lin[8 : 8 + k]
            z[i, 20], z[i, 21], z[i, 22] = f, d, p
            logvar[i] = np.clip(np.log(var7), -24.0, 2.0)
            total_loss += loss
        return z, logvar, total_loss

    def fit_pass2(self, y, tissue, gain, sigma, z1):
        """Pass 2: Tissue regression + 2D Gaussian smoothing + ridge-regularized refit."""
        v = len(y)
        side = int(round(math.sqrt(v)))
        k = self.k

        # Smooth field maps (f, d, p) with 2D Gaussian filter
        if side >= 4:
            f_sm = gaussian_filter(z1[:, 20].reshape(side, side), sigma=1.1, mode="nearest").ravel()
            d_sm = gaussian_filter(z1[:, 21].reshape(side, side), sigma=1.2, mode="nearest").ravel()
            p_sm = gaussian_filter(z1[:, 22].reshape(side, side), sigma=1.1, mode="nearest").ravel()
        else:
            f_sm, d_sm, p_sm = z1[:, 20], z1[:, 21], z1[:, 22]

        # Tissue regression on intrinsic concentrations A/gain and MM/gain
        intr = z1[:, :8] / gain[:, None]
        X_tis = np.column_stack([np.ones(v), tissue[:, 0], tissue[:, 1]])
        beta, *_ = np.linalg.lstsq(X_tis, intr, rcond=None)
        pred_tis = X_tis @ beta
        resid_intr = intr - pred_tis
        if side >= 4:
            sm_res = np.zeros_like(resid_intr)
            for j in range(8):
                sm_res[:, j] = gaussian_filter(
                    resid_intr[:, j].reshape(side, side), sigma=1.6, mode="nearest"
                ).ravel()
        else:
            sm_res = np.zeros_like(resid_intr)
        prior_mean = (pred_tis + sm_res) * gain[:, None]
        prior_mean[:, 0] = np.clip(prior_mean[:, 0], 0.25, 6.0)
        prior_mean[:, 1:8] = np.clip(prior_mean[:, 1:8], 0.0, 6.0)

        # Moderate fixed empirical prior std (~0.12 * SCALE for mets, 0.15 for MM)
        prior_std = np.concatenate([SCALE * 0.12, [0.15]])
        prior_prec = 1.0 / (prior_std ** 2)

        z2 = np.zeros((v, 23), dtype=np.float64)
        logvar2 = np.zeros((v, 7), dtype=np.float64)
        total_loss = 0.0
        for i in range(v):
            lin, f, d, p, loss, var7 = self._fit_voxel_varpro(
                y[i], float(sigma[i]), f_sm[i], d_sm[i], p_sm[i],
                prior_mean=prior_mean[i], prior_prec=prior_prec, n_gn=3
            )
            z2[i, :8] = lin[:8]
            z2[i, 8 : 8 + k] = lin[8 : 8 + k]
            z2[i, 20], z2[i, 21], z2[i, 22] = f, d, p
            logvar2[i] = np.clip(np.log(var7), -24.0, 2.0)
            total_loss += loss
        return z2, logvar2, total_loss
