import sys
sys.path.insert(0, "/tmp")
import numpy as np
import column

def step_full(E, I, W, X, Y, D, C, H, T, theta, u, use, recovery, shift=0.0):
    tau_e = theta[..., 0]
    tau_i = theta[..., 1] + 1.15 * (H + T)
    b_e = theta[..., 2]
    tonic = theta[..., 3]
    net_u = u - 0.12 * (1.0 - X) * E + shift
    E1, I1, W1 = column.advance((E, I, W), (tau_e, tau_i, b_e, tonic), net_u)
    released = X * (-np.expm1(-0.0025 * use * E))
    cleared = Y * (-np.expm1(-2.5 / 12.0))
    refilled = D * (-np.expm1(-2.5 / recovery))
    X1 = X - released + refilled
    Y1 = Y + released - cleared
    D1 = D + cleared - refilled
    capture = C[..., None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
    detach = 0.016 * H
    lock = 0.009 * H
    C1 = C + np.mean(detach - capture, axis=-1)
    H1 = H + capture - detach - lock
    T1 = T + lock
    return E1, I1, W1, X1, Y1, D1, C1, H1, T1

regimes = {
    "Rest":                 (np.array([5.0, 5.0, 15.0, 0.45]), np.array([0.45, 0.55, 6.0, 0.15])),
    "Elevated adaptation":  (np.array([5.0, 5.0, 55.0, 0.50]), np.array([0.45, 0.55, 14.0, 0.15])),
    "Prolonged inhibition": (np.array([5.0, 7.2, 20.0, 0.50]), np.array([0.45, 0.75, 8.0, 0.15])),
    "Fast excitation":      (np.array([4.0, 5.0, 20.0, 0.55]), np.array([0.38, 0.55, 8.0, 0.15])),
}

for name, (mu, sp) in regimes.items():
    E = np.array([[2.0]])
    I = np.array([[8.0]])
    W = np.array([[10.0]])
    X = np.array([[1.0]])
    Y = np.array([[0.0]])
    D = np.array([[0.0]])
    C = np.array([0.3])
    H = np.array([[0.0]])
    T = np.array([[0.0]])
    theta = mu[None, None, :]
    # run 120 steps with u=0 to see equilibrium
    for k in range(120):
        E, I, W, X, Y, D, C, H, T = step_full(E, I, W, X, Y, D, C, H, T, theta, 0.0, 0.5, 500.0)
    # test sensitivity to +0.1*spread in each param and to +0.5 Hz pulse
    print(f"{name:22s}: E={E[0,0]:6.3f}, I={I[0,0]:6.3f}, W={W[0,0]:6.2f}, X={X[0,0]:.3f}, H={H[0,0]:.3f}, T={T[0,0]:.3f}")
    # Jacobian of log(1+E), log(1+I) w.r.t. 10% spread after 32 steps with drive
    sens = []
    for j in range(4):
        th_p = mu.copy(); th_p[j] += 0.1 * sp[j]
        th_m = mu.copy(); th_m[j] -= 0.1 * sp[j]
        outs = []
        for th in (th_p, th_m):
            e, i, w = np.array([[3.0]]), np.array([[10.0]]), np.array([[15.0]])
            x, y, d = np.array([[1.0]]), np.array([[0.0]]), np.array([[0.0]])
            c, h, t = np.array([0.35]), np.array([[0.0]]), np.array([[0.0]])
            traj = []
            for k in range(32):
                u = 0.8 if (8 <= k < 20) else 0.0
                e, i, w, x, y, d, c, h, t = step_full(e, i, w, x, y, d, c, h, t, th[None, None, :], u, 0.5, 500.0)
                if k % 2 == 1:
                    traj.append([np.log1p(e[0,0]), np.log1p(i[0,0])])
            outs.append(np.array(traj))
        diff = np.linalg.norm(outs[0] - outs[1]) / 2.0
        sens.append(diff)
    print("   10%-spread L2 sensitivity [tau_e, tau_i, b_e, tonic]:", [round(s, 4) for s in sens])
