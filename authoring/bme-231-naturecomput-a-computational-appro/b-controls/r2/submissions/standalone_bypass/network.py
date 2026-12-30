"""Regional population coupling port."""
import numpy as np
from column import TF, P_e, P_i
def _local_advance(state, theta, drive):
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * 0.001, i * 0.001
    external = np.maximum(0.0, drive + tonic) * 0.001
    dE = (TF(E, I, external, W_e, P_e, -64.0, tau_e, tau_i) - E) / 20.0
    dI = (TF(E, I, external, 0.0, P_i, -65.0, tau_e, tau_i) - I) / 20.0
    dW = -W_e / 500.0 + b_e * E
    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run the connected protocol with the inferred column parameters."""
    drive = batch["drive"]
    B, N, R, M2 = drive.shape
    L = batch["sham"].shape[2]
    initial = batch["initial"]
    dose = batch["dose"]
    use = batch["use"]
    recovery = batch["recovery"]
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    E = initial[:, :, 0, 0].copy()
    I = initial[:, :, 0, 1].copy()
    W = initial[:, :, 0, 2].copy()
    X = np.ones((B, N), dtype=np.float64)
    Y = np.zeros((B, N), dtype=np.float64)
    D = np.zeros((B, N), dtype=np.float64)
    C = np.zeros((B,), dtype=np.float64)
    H = np.zeros((B, N), dtype=np.float64)
    T = np.zeros((B, N), dtype=np.float64)

    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        C = C + dose[:, r]
        for k in range(M2):
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E
            E1, I1, W1 = _local_advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled
            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C = C + np.mean(detach - capture, axis=1)
            H = H + capture - detach - lock
            T = T + lock
            E, I, W, X, Y, D = E1, I1, W1, X1, Y1, D1

    E0 = start[:, :, 0].copy()
    I0 = start[:, :, 1].copy()
    W0 = 0.82 * W + 0.18 * start[:, :, 2]
    X_f, Y_f, D_f, C_f, H_f, T_f = X, Y, D, C, H, T

    out = np.empty((B, N, 2, L, 3), dtype=np.float64)
    b_idx = np.arange(B)[:, None, None]
    s_idx = np.arange(N)[None, None, :]

    for arm_idx, arm_key in enumerate(("sham", "probe")):
        arm_u = batch[arm_key]
        E = E0.copy(); I = I0.copy(); W = W0.copy()
        X = X_f.copy(); Y = Y_f.copy(); D = D_f.copy()
        C = C_f.copy(); H = H_f.copy(); T = T_f.copy()
        hist_XE = np.empty((B, L + 1, N), dtype=np.float64)
        hist_XE[:, 0, :] = X * E
        for k in range(L):
            t_idx = np.maximum(0, k - lag)
            delayed_XE = hist_XE[b_idx, t_idx, s_idx]
            syn_in = project(delayed_XE, weight)
            u = arm_u[:, :, k] + syn_in
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = u - 0.12 * (1.0 - X) * E
            E1, I1, W1 = _local_advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled
            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C = C + np.mean(detach - capture, axis=1)
            H = H + capture - detach - lock
            T = T + lock
            E, I, W, X, Y, D = E1, I1, W1, X1, Y1, D1
            hist_XE[:, k + 1, :] = X * E
            out[:, :, arm_idx, k, 0] = E
            out[:, :, arm_idx, k, 1] = I
            out[:, :, arm_idx, k, 2] = W

    return out
