"""Control 2: Standalone bypass ignoring MultiScalePatchEmbedding / side channel.

Uses pure 0.5-75 Hz band-limited minimum-norm interpolation on received samples
and projects onto exact per-lead unit energy while preserving observed entries.
"""
from __future__ import annotations

import numpy as np


def _project_unit_energy(y: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
    """Adjust missing entries so each lead has exact unit mean-square energy."""
    out = y.astype(np.float64).copy()
    for c in range(out.shape[1]):
        obs = obs_mask[0, c]
        miss = ~obs
        e_obs = float(np.sum(out[0, c, obs] ** 2))
        target_miss = max(800.0 - e_obs, 1e-12)
        m_vals = out[0, c, miss]
        e_miss = float(np.sum(m_vals ** 2))
        if e_miss < 1e-12:
            m_vals = np.full(m_vals.shape, np.sqrt(target_miss / m_vals.size))
        else:
            m_vals = m_vals * np.sqrt(target_miss / e_miss)
        m_vals = np.clip(m_vals, -11.9, 11.9)
        # Second exact float32-aware adjustment
        out[0, c, miss] = m_vals
        out32 = out[0, c].astype(np.float32)
        out32[obs] = y[0, c, obs].astype(np.float32)
        # Refine scale once so float32 rounded energy is within 2e-7
        for _ in range(3):
            e_cur = float(np.sum(out32.astype(np.float64) ** 2))
            if abs(e_cur / 800.0 - 1.0) <= 1e-7:
                break
            e_obs32 = float(np.sum(out32[obs].astype(np.float64) ** 2))
            e_miss32 = float(np.sum(out32[miss].astype(np.float64) ** 2))
            scale = np.sqrt(max(800.0 - e_obs32, 1e-12) / max(e_miss32, 1e-12))
            out32[miss] = np.clip(out32[miss].astype(np.float64) * scale, -11.95, 11.95).astype(np.float32)
        out[0, c] = out32.astype(np.float64)
    res = out.astype(np.float32)
    res[obs_mask] = y[obs_mask]
    return res


def _build_bandlimit_matrix() -> np.ndarray:
    """Real matrix B of shape [202, 800] whose nullspace is bins 2..300 inclusive."""
    n = 800
    t = np.arange(n, dtype=np.float64)
    rows = [np.ones(n, dtype=np.float64) / np.sqrt(n)]  # bin 0 (DC)
    # bin 1 (cos, sin)
    ang1 = 2.0 * np.pi * 1.0 * t / n
    rows.append(np.sqrt(2.0 / n) * np.cos(ang1))
    rows.append(np.sqrt(2.0 / n) * np.sin(ang1))
    # bins 301..399 (cos, sin)
    for k in range(301, 400):
        ang = 2.0 * np.pi * k * t / n
        rows.append(np.sqrt(2.0 / n) * np.cos(ang))
        rows.append(np.sqrt(2.0 / n) * np.sin(ang))
    # bin 400 (Nyquist)
    rows.append(((-1.0) ** t) / np.sqrt(n))
    return np.stack(rows, axis=0)


_B_MAT = _build_bandlimit_matrix()


def recover_impl(self, received, indices, side, sigma):
    obs_mask = np.isfinite(received)
    y = np.zeros_like(received, dtype=np.float64)
    y[obs_mask] = received[obs_mask].astype(np.float64)

    for c in range(19):
        obs = obs_mask[0, c]
        miss = ~obs
        rhs = -(_B_MAT[:, obs] @ y[0, c, obs])
        A = _B_MAT[:, miss]  # [202, 320]
        # Minimum-norm Tikhonov band-limited solution
        x_m, _, _, _ = np.linalg.lstsq(A, rhs, rcond=1e-4)
        y[0, c, miss] = np.clip(x_m, -11.5, 11.5)

    out = y.astype(np.float32)
    out[obs_mask] = received[obs_mask]
    return _project_unit_energy(out, obs_mask)
