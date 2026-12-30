import numpy as np

def est_gain(path):
    w = np.log(np.maximum(path.optics["witness"], 1e-12))
    med = np.median(w, axis=0)
    modes = path.optics["modes"]
    c = np.linalg.lstsq(modes, med.T, rcond=None)[0]
    G = np.exp((modes @ c).T)
    return np.clip(G, 0.4, 2.5)

def rec_params(path, mixed, gain):
    twoH, W, B = mixed.shape
    H = twoH // 2
    basis = path.optics["basis"]
    u0 = np.clip(mixed[:H], 0.02, 1.5)
    u1 = np.clip(mixed[H:], 0.02, 1.5)
    P0 = np.linalg.lstsq(basis, -np.log(u0).reshape(-1, B).T, rcond=None)[0].T.reshape(H, W, 5)
    P1 = np.linalg.lstsq(basis, -np.log(u1).reshape(-1, B).T, rcond=None)[0].T.reshape(H, W, 5)
    A0 = np.clip(0.5 * (P0[..., 0] + P1[..., 0]), 0.0, 1.0)
    A1 = np.clip(0.5 * (P0[..., 1] + P1[..., 1]), 0.0, 1.0)
    A4 = np.clip(0.5 * (P0[..., 4] + P1[..., 4]), 0.0, 1.0)
    Ht = np.clip(0.5 * (P0[..., 2] + P0[..., 3] + P1[..., 2] + P1[..., 3]), 0.1, 1.0)
    A2 = np.clip(P0[..., 2], 1e-4, Ht - 1e-4)
    E2 = np.clip(np.minimum(P1[..., 2], A2), 1e-4, A2)
    A = np.stack([A0, A1, A2, Ht - A2, A4], axis=-1)
    E = np.stack([A0, A1, E2, Ht - E2, A4], axis=-1)
    return np.clip(np.concatenate([A, E], axis=0), 0.0, 1.0)
