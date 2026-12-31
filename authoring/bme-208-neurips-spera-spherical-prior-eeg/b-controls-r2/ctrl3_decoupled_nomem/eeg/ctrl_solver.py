"""Control 3: Decoupled static per-gate ridge solver ignoring H memory, cap motion, route switching, and rails."""
import numpy as np

def recover_gate(net, record, G):
    C, K = G.shape
    L = 10
    g = int(record["gap"][0])
    D = record["leads"][0]
    M = D.shape[0]
    m_top = M // 2
    y = record["y"][0]
    amp_N = record["amp"][0, :K]
    A = D @ (G * amp_N[None, :])
    A_top = A[:m_top]
    sig2 = record["sigma"][0, :m_top] ** 2
    P = A_top.T @ (A_top / sig2[:, None]) + np.eye(K)
    rhs = A_top.T @ (y[:m_top] / sig2[:, None])
    z_hat = np.linalg.solve(P, rhs)
    uN = z_hat * amp_N[:, None]
    w = G @ uN
    mx = np.max(np.abs(w))
    if mx > 14.99:
        w = w * (14.99 / mx)
    p_f = float(record["fault"][0])
    used = np.where(np.any(D != 0.0, axis=0))[0]
    contact = np.zeros((1, C + 1), dtype=np.float64)
    contact[0, used] = p_f / len(used)
    contact[0, C] = 1.0 - p_f
    clock = np.full((1, g + 1), 1.0 / (g + 1), dtype=np.float64)
    return w[None, :, :], clock, contact
