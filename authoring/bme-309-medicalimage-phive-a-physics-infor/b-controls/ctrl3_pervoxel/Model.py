"""Control 3: Decoupled per-voxel L2 nonlinear least squares (fixed K=6, no spatial/robust coupling)."""
import math
import numpy as np
from core import Decoder, L, N, P1, P2, SCALE, TIME, basis, spline_matrix


class Encoder_Model(Decoder):
    def __init__(self, k=6):
        super().__init__(k)
        self.k = int(k)
        self._basis_np = basis()  # (512, 8) complex
        self._design_np = spline_matrix(self.k)  # (114, k) real

    def _design_for_fdp(self, f, d, p):
        # Compute (114, 8) real cropped basis matrix for scalar f, d, p
        mod = np.exp((-d) * TIME + 1j * (p - 2.0 * math.pi * f * TIME))
        fid = self._basis_np * mod[:, None]  # (512, 8)
        spec = np.fft.fftshift(np.fft.fft(fid, axis=0), axes=0)[P1:P2, :].real
        return np.hstack([spec, self._design_np])  # (114, 8+k)

    def forward(self, y, tissue, gain, sigma):
        v = len(y)
        k = self.k
        z = np.zeros((v, 23), dtype=np.float64)
        logvar = np.full((v, 7), -5.0, dtype=np.float64)

        # Coarse grid over f, p at d=28
        f_grid = np.linspace(-36.0, 36.0, 19)
        p_grid = np.linspace(-1.2, 1.2, 9)
        d0 = 28.0
        # Precompute QR projections for coarse grid
        grid_specs = []
        for fv in f_grid:
            for pv in p_grid:
                X = self._design_for_fdp(fv, d0, pv)
                Q, _ = np.linalg.qr(X, mode="reduced")
                grid_specs.append((fv, pv, Q))

        for i in range(v):
            yi = y[i]
            best_rss = np.inf
            best_f, best_p = 0.0, 0.0
            for fv, pv, Q in grid_specs:
                proj = Q @ (Q.T @ yi)
                rss = float(np.sum((yi - proj) ** 2))
                if rss < best_rss:
                    best_rss = rss
                    best_f, best_p = fv, pv

            # Simple coordinate refinement of (f, d, p) with L2 variable projection
            f, d, p = best_f, d0, best_p
            for step_f, step_d, step_p in [(4.0, 12.0, 0.15), (1.5, 5.0, 0.06), (0.5, 2.0, 0.02)]:
                for _ in range(2):
                    # f
                    for df in (-step_f, step_f):
                        fc = float(np.clip(f + df, -49.0, 49.0))
                        X = self._design_for_fdp(fc, d, p)
                        coef, *_ = np.linalg.lstsq(X, yi, rcond=None)
                        rss = float(np.sum((yi - X @ coef) ** 2))
                        if rss < best_rss:
                            best_rss, f = rss, fc
                    # d
                    for dd in (-step_d, step_d):
                        dc = float(np.clip(d + dd, 1.0, 108.0))
                        X = self._design_for_fdp(f, dc, p)
                        coef, *_ = np.linalg.lstsq(X, yi, rcond=None)
                        rss = float(np.sum((yi - X @ coef) ** 2))
                        if rss < best_rss:
                            best_rss, d = rss, dc
                    # p
                    for dp in (-step_p, step_p):
                        pc = float(np.clip(p + dp, -1.48, 1.48))
                        X = self._design_for_fdp(f, d, pc)
                        coef, *_ = np.linalg.lstsq(X, yi, rcond=None)
                        rss = float(np.sum((yi - X @ coef) ** 2))
                        if rss < best_rss:
                            best_rss, p = rss, pc

            X = self._design_for_fdp(f, d, p)
            coef, *_ = np.linalg.lstsq(X, yi, rcond=None)
            z[i, 0] = np.clip(coef[0], 0.25, 6.0)
            z[i, 1:8] = np.clip(coef[1:8], 0.0, 6.0)
            z[i, 8 : 8 + k] = np.clip(coef[8 : 8 + k], -300.0, 300.0)
            z[i, 20], z[i, 21], z[i, 22] = f, d, p

            # Raw single-voxel CRLB variance
            XtX = X.T @ X + 1e-6 * np.eye(X.shape[1])
            cov = np.linalg.inv(XtX) * (sigma[i] ** 2)
            lv = np.log(np.maximum(np.diag(cov)[:7], 1e-10))
            logvar[i] = np.clip(lv, -24.0, 2.0)

        return z, logvar
