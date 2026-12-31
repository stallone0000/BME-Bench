#!/usr/bin/env bash
# Control 3: decoupled-naive (exact adjoint, per-frame pilot (g,d), per-frame mean removal,
# ignores DC feedback b state and mechanical L->P coupling)
cat <<'PY' > /workspace/naive_solver.py
import numpy as np

_T_EXT = np.arange(-2, 20, dtype=np.float64)
_P_EXT = 22.0 * np.cos(2.0 * np.pi * 50.0 * _T_EXT / 200.0) + 18.0 * np.sin(2.0 * np.pi * 80.0 * _T_EXT / 200.0)
_D_GRID = np.linspace(0.0, 2.0, 81)
_P_BASIS = np.empty((len(_D_GRID), 20), dtype=np.float64)
for _i, _d in enumerate(_D_GRID):
    _l = min(1, int(np.floor(_d)))
    _f = _d - _l
    _idx1 = np.arange(20) + 2 - _l
    _P_BASIS[_i] = (1.0 - _f) * _P_EXT[_idx1] + _f * _P_EXT[_idx1 - 1]
_P_NORM2 = np.sum(_P_BASIS ** 2, axis=1)


def solve_frame(state, eeg, visible, fields, dynamics, sigma, front_end):
    neg, fraction, rate, L, P, sd = front_end
    C = eeg.shape[0]
    vis = visible[:, 0]
    vis_idx = np.flatnonzero(vis)

    # Estimate per-frame (g, d) from pilot independently, subtract channel mean (ignoring b, m, h)
    g_est = np.ones(C, dtype=np.float64)
    d_est = np.ones(C, dtype=np.float64)
    clean_w = np.zeros((C, 20), dtype=np.float64)
    weights = np.zeros(C, dtype=np.float64)

    for c in vis_idx:
        y = eeg[c]
        yc = y - np.mean(y)
        dots = _P_BASIS @ yc
        g_cand = np.clip(dots / _P_NORM2, 0.2, 2.0)
        res = yc[None, :] - g_cand[:, None] * _P_BASIS
        errs = np.sum(res ** 2, axis=1)
        best = int(np.argmin(errs))
        g_c = float(g_cand[best])
        if g_c < 0.55 or g_c > 1.45:
            continue
        g_est[c] = g_c
        d_est[c] = float(_D_GRID[best])
        w_c = yc / g_c - _P_BASIS[best]
        # Simple integer shift compensation
        shift = int(np.round(d_est[c]))
        if shift > 0:
            w_aligned = np.empty(20, dtype=np.float64)
            w_aligned[:20 - shift] = w_c[shift:]
            w_aligned[20 - shift:] = w_c[-1]
        else:
            w_aligned = w_c
        clean_w[c] = w_aligned
        weights[c] = 1.0 / (sigma[c] ** 2 + 2.0)

    # Build M = I - diag(fraction) E_neg
    M = np.eye(C, dtype=np.float64)
    M[np.arange(C), neg] -= fraction
    MA = M @ fields  # (C, 8)
    H = np.column_stack([MA, np.ones(C, dtype=np.float64)])  # (C, 9)

    W = weights
    HtW = H.T * W[None, :]
    G = HtW @ H + np.diag([0.05] * 8 + [1e-4])
    rhs = HtW @ clean_w  # (9, 20)
    sol = np.linalg.solve(G, rhs)
    modes = np.clip(sol[:8], -900.0, 900.0)
    return modes.astype(np.float64, copy=False)
PY

python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/spatial.py")
prefix = p.read_bytes().split(b"    # Extension point\n")[0] + b"    # Extension point\n"
body = b'''    def adjoint(self, channel_idx, region_idx):
        ch = channel_idx.detach().cpu().numpy().astype(np.int64)
        reg = region_idx.detach().cpu().numpy().astype(np.int64)
        wf = self.fine_grade_spatial_filters.detach().cpu().numpy().astype(np.float64)
        wc = self.coarse_grade_spatial_filters.detach().cpu().numpy().astype(np.float64)
        out = wf[ch - 1].copy()
        nz = reg != 0
        if np.any(nz):
            uniq, inv, cnt = np.unique(reg[nz], return_inverse=True, return_counts=True)
            out[nz] += wc[uniq[inv] - 1] / cnt[inv, None]
        return out

    def recover(self, eeg, visible, fields, dynamics, sigma):
        import naive_solver
        if not hasattr(self, "_naive_state"):
            self._naive_state = {}
        return naive_solver.solve_frame(self._naive_state, eeg, visible, fields, dynamics, sigma, self.front_end)
'''
p.write_bytes(prefix + body)
PY
