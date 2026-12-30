#!/usr/bin/env bash
set -euo pipefail
# Role B affine control with the current static oracle.
bash /solution/solve.sh
cat > /workspace/fedrad/runtime/respiratory.py <<'PY'
# Strong competent classical baseline: joint robust IRLS 12-DOF 3D affine + photometric shading tracker with state.
import numpy as np
from scipy.ndimage import map_coordinates

def _affine_basis(pts_mm):
    z, y, x = pts_mm.T / 12.0
    return np.stack((np.ones_like(z), z, y, x), axis=1)

def track_phase(reference, mask, spacing, measured, pairs, state):
    sp = np.asarray(spacing, dtype=np.float64)
    centre = (np.array(reference.shape, dtype=np.float64) - 1.0) * 0.5
    src = pairs[:, :3].astype(np.float64)
    dst = pairs[:, 3:].astype(np.float64)
    A = _affine_basis(src)
    prior = np.frombuffer(state, "<f8").reshape(4, 3) if state else np.zeros((4, 3), dtype=np.float64)
    rhs = dst + _affine_basis(dst) @ prior - src
    reg = np.diag([0.02, 0.35, 0.35, 0.35])

    # IRLS robust affine fit on noisy correspondences (suppressing <=25% gross mismatches)
    w = np.ones(len(A), dtype=np.float64)
    beta = prior.copy()
    for it in range(7):
        L = A.T * w
        beta = np.linalg.solve(L @ A + reg, L @ rhs)
        err2 = np.sum((A @ beta - rhs) ** 2, axis=1)
        w = 1.0 / (1.0 + err2 / (0.50 if it == 0 else 0.25))

    # Joint Gauss-Newton photometric alignment with exposure gain, offset, and linear 3D shading ramp
    seen = np.argwhere(np.isfinite(measured))
    if len(seen) > 0:
        samples = measured[tuple(seen.T)].astype(np.float64)
        pts = (seen - centre) * sp
        B = _affine_basis(pts)
        shade = np.column_stack((np.ones(len(B)), pts / 12.0))
        filt = np.ones(len(B), dtype=np.float64)
        photo_prior = np.diag([400.0 ** 2, 0.5, 3.0, 3.0, 3.0])
        I = np.eye(3)
        for it in range(7):
            q = (seen + (B @ beta) / sp).T
            y = map_coordinates(reference, q, order=1, mode="nearest", output=float)
            P = np.column_stack([y, shade])
            fit = np.linalg.solve((P.T * filt) @ P + photo_prior, P.T @ (filt * (samples - y)))
            gain = 1.0 + fit[0]
            res = samples - y - P @ fit
            scale = 150.0 if it < 2 else 95.0
            filt = 1.0 / (1.0 + (res / scale) ** 2)
            h = 0.10 if it < 2 else 0.025
            grad = np.stack([
                (map_coordinates(reference, q + d[:, None] * h, order=1, mode="nearest", output=float)
                 - map_coordinates(reference, q - d[:, None] * h, order=1, mode="nearest", output=float))
                for d in I
            ], axis=1) * gain / (2.0 * h * sp)
            J = (B[:, :, None] * grad[:, None, :]).reshape(len(B), -1)
            Jw = J.T * (filt * (0.25 / 44.0) ** 2)
            w = 1.0 / (1.0 + np.sum((A @ beta - rhs) ** 2, axis=1) / 0.25)
            L = A.T * w
            H = Jw @ J + np.kron(L @ A + reg, I)
            step = Jw @ res + (L @ (rhs - A @ beta) - reg @ beta).ravel()
            beta = beta + np.linalg.solve(H, step).reshape(4, 3)

    grid = np.indices(reference.shape).reshape(3, -1).T
    pull = (_affine_basis((grid - centre) * sp) @ beta).T.reshape(3, *reference.shape)
    deriv = np.stack([np.gradient(v, *sp) for v in pull])
    while np.abs(pull).max() > 8.0 or np.linalg.det(np.moveaxis(deriv, (0, 1), (-2, -1)) + np.eye(3)).min() <= 0.05:
        pull *= 0.9
        deriv *= 0.9
        beta *= 0.9
    return pull.astype(np.float32), beta.astype("<f8").tobytes()
PY
