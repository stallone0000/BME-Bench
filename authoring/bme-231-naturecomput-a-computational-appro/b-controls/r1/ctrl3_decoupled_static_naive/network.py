"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def _step_res(e, x, y, d_res, recovery, use):
    rel = x * (-np.expm1(-0.0025 * use * e))
    clr = y * (-np.expm1(-2.5 / 12.0))
    ref = d_res * (-np.expm1(-2.5 / recovery))
    return x - rel + ref, y + rel - clr, d_res + clr - ref


def replay(batch, theta):
    """Exact connected protocol using column.advance."""
    drive = batch["drive"]
    b, n, r, ticks = drive.shape
    x = np.ones((b, n), dtype=np.float64)
    y = np.zeros((b, n), dtype=np.float64)
    d_res = np.zeros((b, n), dtype=np.float64)
    w = batch["initial"][:, :, 0, 2].copy()
    pars_c = tuple(theta[..., j] for j in range(4))
    rec = batch["recovery"]
    use = batch["use"]

    for ep in range(r):
        e = batch["initial"][:, :, ep, 0].copy()
        i = batch["initial"][:, :, ep, 1].copy()
        if ep > 0:
            w = 0.82 * w + 0.18 * batch["initial"][:, :, ep, 2]
        for t in range(ticks):
            u = drive[:, :, ep, t] - 0.12 * (1.0 - x) * e
            xn, yn, dn = _step_res(e, x, y, d_res, rec, use)
            e, i, w = advance((e, i, w), pars_c, u)
            x, y, d_res = xn, yn, dn

    # Reconnection boundary
    e0 = batch["start"][:, :, 0]
    i0 = batch["start"][:, :, 1]
    w0 = 0.82 * w + 0.18 * batch["start"][:, :, 2]

    l_steps = batch["sham"].shape[2]
    e = np.broadcast_to(e0[:, None, :], (b, 2, n)).copy()
    i = np.broadcast_to(i0[:, None, :], (b, 2, n)).copy()
    w = np.broadcast_to(w0[:, None, :], (b, 2, n)).copy()
    x = np.broadcast_to(x[:, None, :], (b, 2, n)).copy()
    y = np.broadcast_to(y[:, None, :], (b, 2, n)).copy()
    d_res = np.broadcast_to(d_res[:, None, :], (b, 2, n)).copy()

    pars_r = tuple(theta[:, None, :, j] for j in range(4))
    rec_r = rec[:, None, :]
    use_r = use[:, None, :]
    ext = np.stack([batch["sham"], batch["probe"]], axis=1)
    out = np.empty((b, 2, n, l_steps, 3), dtype=np.float64)

    weight = batch["weight"]
    lag = batch["lag"]
    row, col = np.nonzero(weight.reshape(-1, n))
    sub = row // n
    delay = lag[sub, row % n, col]
    wt = weight[sub, row % n, col]
    xe_hist = np.empty((l_steps, b, n, 2), dtype=np.float64)

    for k in range(l_steps):
        xe_hist[k] = (e * x).transpose(0, 2, 1)
        src = xe_hist[np.maximum(0, k - delay), sub, col]
        inc = np.stack(
            [np.bincount(row, weights=wt * src[:, arm], minlength=b * n).reshape(b, n) for arm in range(2)],
            axis=1,
        )
        u = ext[..., k] + inc - 0.12 * (1.0 - x) * e
        xn, yn, dn = _step_res(e, x, y, d_res, rec_r, use_r)
        e, i, w = advance((e, i, w), pars_r, u)
        x, y, d_res = xn, yn, dn
        out[..., k, 0] = e
        out[..., k, 1] = i
        out[..., k, 2] = w
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3, 4), dtype=np.float64)
