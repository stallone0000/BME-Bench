import numpy as np


def infer(p):
    """Control 3 (decoupled/naive): per-flash independent ridge regression ignoring AR(1), nuisance, deconvolution, and Markov transitions."""
    eeg = p["eeg"].astype(np.float64)
    live = p["live"]
    isi = int(p["isi"])
    h = p["h"]
    gain = p["gain"]
    R, N, C, T = eeg.shape
    D = h.shape[0]
    J = p["initial"].shape[0]

    # Simple baseline-subtracted per-flash ridge regression
    xhat = np.zeros((N, R, J, D), dtype=np.float64)
    for r in range(R):
        idx = np.flatnonzero(live[r])
        if len(idx) == 0:
            continue
        H_mat = (gain[r, idx][None, :, None] * h[:, idx, :]).reshape(D, -1)  # (D, m*200)
        G_inv = np.linalg.inv(H_mat @ H_mat.T + 1.0 * np.eye(D))
        # Crude baseline removal using pre-stimulus 40 samples
        y_run = eeg[r][:, idx, :] - eeg[r][:, idx, :40].mean(axis=-1, keepdims=True)
        for j in range(J):
            t0 = 40 + j * isi
            y_win = y_run[:, :, t0 : t0 + 200].reshape(N, -1)
            xhat[:, r, j, :] = (y_win @ H_mat.T) @ G_inv.T

    # Score each slot by mean max dot product to other runs
    scores = np.zeros((N, R, J), dtype=np.float64)
    for r in range(R):
        for r2 in range(R):
            if r == r2:
                continue
            dots = np.einsum("njd,nkd->njk", xhat[:, r], xhat[:, r2])
            scores[:, r, :] += np.max(dots, axis=-1) / (R - 1)
    scores -= scores.max(axis=-1, keepdims=True)
    P = np.exp(scores * 0.5)
    P /= P.sum(axis=-1, keepdims=True)

    # Estimate M[n, j] from run 0 weighted with other runs' soft mean
    e_other = np.einsum("nrj,nrjd->nd", P[:, 1:], xhat[:, 1:]) / (R - 1)
    M = np.clip(0.5 * xhat[:, 0] + 0.5 * e_other[:, None, :], -12.0, 12.0)
    return P, M
