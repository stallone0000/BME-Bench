"""Regional population coupling port."""
import numpy as np
from column import advance


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Exact connected protocol using column.advance."""
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]
    sham = batch["sham"]
    probe = batch["probe"]
    B, N, L = sham.shape
    max_lag = int(lag.max())

    E_hist = np.empty((B, 2, L + max_lag + 1, N), dtype=np.float64)
    E_hist[:, :, :max_lag + 1, :] = start[:, None, None, :, 0]

    e = np.broadcast_to(start[:, None, :, 0], (B, 2, N)).copy()
    i = np.broadcast_to(start[:, None, :, 1], (B, 2, N)).copy()
    w = np.broadcast_to(start[:, None, :, 2], (B, 2, N)).copy()
    th = (
        theta[:, None, :, 0],
        theta[:, None, :, 1],
        theta[:, None, :, 2],
        theta[:, None, :, 3],
    )
    drives = np.stack([sham, probe], axis=1)
    out = np.empty((B, 2, N, L, 3), dtype=np.float64)

    b_idx = np.arange(B)[:, None, None, None]
    a_idx = np.arange(2)[None, :, None, None]
    s_idx = np.arange(N)[None, None, None, :]

    for k in range(L):
        t_idx = np.maximum(0, k - lag) + max_lag
        src_E = E_hist[b_idx, a_idx, t_idx[:, None, :, :], s_idx]
        incoming = project(src_E, weight[:, None, :, :])
        ext = drives[:, :, :, k] + incoming
        e, i, w = advance((e, i, w), th, ext)
        E_hist[:, :, k + 1 + max_lag, :] = e
        out[:, :, :, k, 0] = e
        out[:, :, :, k, 1] = i
        out[:, :, :, k, 2] = w
    return np.ascontiguousarray(np.transpose(out, (0, 2, 1, 3, 4)), dtype=np.float64)
