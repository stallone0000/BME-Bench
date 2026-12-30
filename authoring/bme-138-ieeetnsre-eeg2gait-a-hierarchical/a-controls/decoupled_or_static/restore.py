# Strictly causal static-montage robust linear demixer (zero cap displacement d=0).
n = len(eeg)
if n == 0:
    return np.empty((0, 12), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

valid = np.isfinite(eeg)
y_w = np.where(valid, eeg / sigma[None, :], 0.0)
L_w = lead / sigma[:, None]
u_n, s_n, _ = np.linalg.svd(nuisance / sigma[:, None], full_matrices=False)
B_w = u_n[:, s_n > s_n[0] * 1e-10]
B_wT = B_w.T
I_b = 1e-7 * np.eye(B_w.shape[1])
I_12 = np.eye(12)

z_out = np.empty((n, 12), dtype=np.float64)
z_state = np.zeros(12, dtype=np.float64)
for t in range(n):
    obs = valid[t].astype(np.float64)
    if np.sum(obs) >= 16:
        w = obs.copy()
        zt = z_state.copy()
        for _ in range(4):
            wb = B_w * w[:, None]
            BtB = B_wT @ wb + I_b
            BtL = wb.T @ L_w
            err = y_w[t] - L_w @ zt
            Bte = wb.T @ err
            sol = np.linalg.solve(BtB, np.column_stack((BtL, Bte)))
            r_p = err - B_w @ sol[:, -1]
            w = obs / (1.0 + (r_p / 2.6) ** 2)
            wL = L_w * w[:, None]
            H = L_w.T @ wL - BtL.T @ sol[:, :-1] + 2.0 * I_12
            g = wL.T @ err - BtL.T @ sol[:, -1] - 0.15 * zt
            zt += np.linalg.solve(H, g)
        z_state = 0.55 * z_state + 0.45 * np.clip(zt, -1.5, 1.5)
    z_out[t] = z_state
return z_out, np.zeros((n, 2), dtype=np.float64)
