import numpy as np

STATIONS = np.array([0.0, 0.08, 0.2, 0.4, 0.7, 1.0], dtype=np.float64)


def profile(c, coeff, ranges, rows):
    n = len(rows)
    gap = np.full(n, np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if r['d_perp_frame'] is not None:
            gap[i] = np.clip(float(r['d_perp_frame']), 0.0, 6.0)
    idx = np.arange(n)
    good = np.isfinite(gap)
    if np.any(good):
        gap = np.interp(idx, idx[good], gap[good])
    else:
        gap[:] = 0.0

    z_tip = np.array([rows[i]['intercept'] - gap[i] / rows[i]['projection'] for i in range(n)], dtype=np.float64)
    z_out = np.zeros((n, 6), dtype=np.float64)
    v_grid, u_grid = np.indices((80, 96), dtype=np.float64)
    depth = c['depth'].astype(np.float64)
    mask = c['mask']
    for i in range(n):
        du, dv = c['shaft'][i] - c['tip'][i]
        L = max(np.hypot(du, dv), 1e-6)
        s = ((u_grid - c['tip'][i, 0]) * du + (v_grid - c['tip'][i, 1]) * dv) / (L * L)
        km = (mask[i] == 1) & (depth[i] > 0) & (s >= 0.0) & (s <= 1.05)
        if np.sum(km) >= 6:
            sk = s[km]
            zk = depth[i][km]
            A = np.column_stack([np.ones_like(sk), sk])
            p, *_ = np.linalg.lstsq(A, zk, rcond=None)
            z_out[i] = p[0] + p[1] * STATIONS
            z_out[i, 0] = z_tip[i]
        else:
            z_out[i] = z_tip[i]
    return z_out
