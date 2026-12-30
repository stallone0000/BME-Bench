"""Control 2 (Round 1): Standalone bypass ignoring installed MultiScalePatchEmbedding."""
import numpy as np


def recover_impl(self, received, indices, side, sigma):
    # Pure signal-processing interpolation (bandlimit [0.5, 75] Hz + smoothness + exact unit power),
    # completely ignoring self (MultiScalePatchEmbedding), side, indices, sigma, H, and (d, a).
    x_in = received[0].astype(np.float64).copy()
    out = np.empty_like(received)

    f = np.fft.rfftfreq(800, 0.005)
    phase = np.outer(np.arange(800), f[(f > 75.0) | (f < 0.5)]) * (2.0 * np.pi / 200.0)
    stop = np.column_stack([np.cos(phase), np.sin(phase[:, 1:-1])]) / 20.0

    eye = np.eye(800, dtype=np.float64)
    d1 = np.diff(eye, n=1, axis=0)
    d2 = np.diff(eye, n=2, axis=0)
    prec = 0.005 * eye + d1.T @ d1 + 0.5 * d2.T @ d2

    for c in range(19):
        row = x_in[c]
        nan_mask = np.isnan(row)
        lost = np.where(nan_mask)[0]
        obs = ~nan_mask
        x = np.nan_to_num(row, nan=0.0)

        # Eliminate stopband via QR
        q, r = np.linalg.qr(stop[lost], mode="complete")
        k = stop.shape[1]
        rhs = -x @ stop
        root = q[:, :k] @ np.linalg.solve(r[:k, :k].T, rhs)
        basis = q[:, k:]
        x[lost] = root

        # Smoothness-minimizing projection in remaining nullspace
        P_u = prec[np.ix_(lost, lost)]
        b_u = (x @ prec)[lost]
        H = basis.T @ P_u @ basis
        g = basis.T @ b_u
        step = np.linalg.solve(H, g)
        x[lost] -= basis @ step

        # Project onto unit power sphere on missing entries while staying in bandlimited nullspace
        for _ in range(6):
            err = (np.sum(x * x) - 800.0) * 0.5
            if abs(err) < 1e-8:
                break
            u = basis.T @ x[lost]
            denom = float(np.dot(u, u)) + 1e-12
            x[lost] -= basis @ (u * (err / denom))

        x = np.clip(x, -12.0, 12.0)
        y_c = x.astype(np.float32)
        y_c[obs] = received[0, c, obs]
        out[0, c] = y_c
    return out
