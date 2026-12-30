"""Control 2: Standalone bypass (ignores frozen neural front-end & side telemetry).

Uses exact 0.5-75 Hz bandlimit + 1/f spectral Tikhonov interpolation from observed
samples only, preserving finite samples exactly.
"""
import numpy as np


def recover_impl(self, received, indices, side, sigma):
    B, C, T = received.shape
    freqs = np.arange(T // 2 + 1, dtype=np.float64) * (200.0 / T)
    # Build orthonormal DFT basis for in-band k=2..300 [800, 598]
    t = np.arange(T, dtype=np.float64)
    cols = []
    weights = []
    for k in range(2, 301):
        f = k * 0.25
        w = f ** 1.35  # 1/f^1.35 amplitude prior -> penalty proportional to f^1.35
        cols.append(np.sqrt(2.0 / T) * np.cos(2.0 * np.pi * k * t / T))
        cols.append(np.sqrt(2.0 / T) * np.sin(2.0 * np.pi * k * t / T))
        weights.extend([w, w])
    U = np.stack(cols, axis=1)  # [800, 598]
    reg = np.array(weights, dtype=np.float64) ** 2

    out = np.empty_like(received, dtype=np.float32)
    for b in range(B):
        for c in range(C):
            y_obs = received[b, c].astype(np.float64)
            obs = np.isfinite(y_obs)
            Uo = U[obs]
            # Solve (Uo^T Uo + lam * diag(reg)) coef = Uo^T y_obs
            A = Uo.T @ Uo + np.diag(1e-4 * reg)
            rhs = Uo.T @ y_obs[obs]
            coef = np.linalg.solve(A, rhs)
            rec = (U @ coef).astype(np.float32)
            rec[obs] = received[b, c, obs]
            rec = np.clip(rec, -12.0, 12.0)
            rec[obs] = received[b, c, obs]
            out[b, c] = rec
    return out
