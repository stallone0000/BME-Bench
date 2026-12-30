"""GPL-3.0. Adapted 2026-12-30 for float line integrals, positive polarity and calibration."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import csr_matrix
import bolus_simulation as flow


def _residual_from_pair(reconstruction, original, boost=0.5):
    diff = reconstruction.astype(float) - original.astype(float)
    return np.clip(diff / boost, 0, 255)


def response(c):
    h, w = c['ref'].shape
    return csr_matrix((c['value'], (c['pixel'], c['node'])),
                      shape=(h*w, len(c['tree'])))


def fields(c):
    y, x = np.indices(c['ref'].shape, dtype=float)
    u = 2*x/(x.shape[1]-1) - 1
    v = 2*y/(x.shape[0]-1) - 1
    return np.array([y, x]), np.array([np.ones_like(u), u, v, u*v, np.cos(np.pi*u)*np.cos(np.pi*v)])


def render(c, q, warp, shift):
    t0, curves = flow.propagate(c, q)
    pos, basis = fields(c)
    proj = (response(c) @ curves.T).T.reshape(c['cine'].shape)
    bg, vessels = [], []
    for img, a, d in zip(proj, warp, shift):
        coords = pos + (a @ basis.reshape(5, -1)).reshape(pos.shape)
        bg.append(map_coordinates(c['ref'], coords, order=1, mode='nearest'))
        vessels.append(map_coordinates(img, pos-d[:, None, None], order=1, mode='grid-constant', cval=0.))
    bg = np.array(bg)
    residual = _residual_from_pair(bg, bg - q[-1]*np.array(vessels))
    return bg, residual, curves


def predict_sequence(case):
    q, warp, shift = estimate(case, flow.fit)
    return q, warp, shift, *render(case, q, warp, shift)


# === extension ===
def estimate(case, fit):
    T, H, W = case['cine'].shape
    ref = case['ref']
    cine = case['cine']
    pos, basis = fields(case)
    B_flat = basis.reshape(5, -1)
    gy, gx = np.gradient(ref)

    warp = np.zeros((T, 2, 5), dtype=np.float64)
    bg = np.zeros_like(cine)
    for t in range(T):
        w = np.zeros((2, 5), dtype=np.float64)
        for _ in range(5):
            coords = pos + (w @ B_flat).reshape(pos.shape)
            warped = map_coordinates(ref, coords, order=1, mode='nearest')
            wy = map_coordinates(gy, coords, order=1, mode='nearest')
            wx = map_coordinates(gx, coords, order=1, mode='nearest')
            r = (cine[t] - warped).ravel()
            J = np.vstack([wy.ravel()[None, :] * B_flat, wx.ravel()[None, :] * B_flat]).T
            A = J.T @ J + 1e-3 * np.eye(10)
            dw = np.linalg.solve(A, J.T @ r)
            w = np.clip(w + dw.reshape(2, 5), -5.0, 5.0)
        warp[t] = w
        coords = pos + (w @ B_flat).reshape(pos.shape)
        bg[t] = map_coordinates(ref, coords, order=1, mode='nearest')

    shift = np.zeros((T, 2), dtype=np.float64)
    deficit = np.clip(bg - cine, 0.0, 255.0)
    q = fit(case, deficit)
    return q.astype(np.float64), warp.astype(np.float64), shift.astype(np.float64)
