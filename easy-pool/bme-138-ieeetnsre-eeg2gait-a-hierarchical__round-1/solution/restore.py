# Strictly causal moving-montage EEG restoration with coherent cap-slip detection
# and per-electrode impedance/polarization reliability tracking.
n = len(eeg)
if n == 0:
    return np.empty((0, 12), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

dt = 0.01
harm = np.arange(1, 4, dtype=np.float64)
orders = np.repeat(harm, 2)

valid = np.isfinite(eeg)
y_w = np.where(valid, eeg / sigma[None, :], 0.0)
L_w = lead / sigma[:, None]
G_w = gradient / sigma[None, :, None]

u_n, s_n, _ = np.linalg.svd(nuisance / sigma[:, None], full_matrices=False)
B_w = u_n[:, s_n > s_n[0] * 1e-10]
B_wT = B_w.T
rank_b = B_w.shape[1]
resid_scale = np.sqrt(np.maximum(0.25, 1.0 - np.sum(B_w ** 2, axis=1)))
I_b = 1e-7 * np.eye(rank_b)
I_12 = 1e-9 * np.eye(12)
I_2 = 0.05 * np.eye(2)
I_4 = 0.50 * np.eye(4)

def motor_basis(phi_L, amp_L, phi_R, amp_R):
    ph = np.array([phi_L, phi_R])[:, None] * harm[None, :]
    c = np.cos(ph)
    s = np.sin(ph)
    uv = np.stack((c, s), axis=-1).reshape(2, 6)
    ds = np.stack((-s, c), axis=-1).reshape(2, 6) * orders[None, :]
    amp = np.array([amp_L, amp_R])[:, None]
    return (amp * uv).reshape(12), amp * ds, uv

def schur_project(J, err, w):
    wb = B_w * w[:, None]
    BtB = B_wT @ wb + I_b
    BtJ = wb.T @ J
    Bte = wb.T @ err
    sol = np.linalg.solve(BtB, np.column_stack((BtJ, Bte)))
    bg_hat = sol[:, -1]
    r_proj = err - B_w @ bg_hat
    wJ = J * w[:, None]
    return J.T @ wJ - BtJ.T @ sol[:, :-1], wJ.T @ err - BtJ.T @ bg_hat, r_proj, bg_hat

def huber_loss(u_vec, w_vec, c=2.7):
    au = np.abs(u_vec)
    return float(np.sum(w_vec * np.where(au <= c, 0.5 * u_vec * u_vec, c * (au - 0.5 * c))))

def q_cwa_2(q_val):
    dt2 = dt * dt
    dt3 = dt2 * dt
    return q_val * np.array([[dt3 / 3.0, dt2 / 2.0], [dt2 / 2.0, dt]])

# --- Frame 0 exact causal snapshot initialization ---
obs0 = valid[0].astype(np.float64)
y0 = y_w[0]
w0 = obs0.copy()
z0_lin = np.zeros(12)
for _ in range(6):
    H, g_v, r_p, _ = schur_project(L_w, y0 - L_w @ z0_lin, w0)
    z0_lin += np.linalg.solve(H + 1.5 * np.eye(12), g_v - 0.1 * z0_lin)
    w0 = obs0 / (1.0 + (r_p / resid_scale / 2.6) ** 2)

grid = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
gh = grid[:, None] * harm[None, :]
T_grid = np.stack((np.cos(gh), np.sin(gh)), axis=-1).reshape(64, 6)
sc_L = np.clip((T_grid @ z0_lin[:6]) / 3.0, 0.5, 1.35)
sc_R = np.clip((T_grid @ z0_lin[6:]) / 3.0, 0.5, 1.35)
cands = []
for iL in range(64):
    aL = sc_L[iL]
    eL = np.sum((z0_lin[:6] - aL * T_grid[iL]) ** 2)
    for off in range(-5, 6):
        iR = (iL + 32 + off) % 64
        aR = sc_R[iR]
        err_z = eL + np.sum((z0_lin[6:] - aR * T_grid[iR]) ** 2)
        cands.append((err_z, grid[iL], aL, grid[iL] + np.pi + off * (2.0 * np.pi / 64.0), aR))
cands.sort(key=lambda item: item[0])

best_cost = np.inf
best_x0 = None
J6 = np.empty((59, 6))
for _, pL, aL, pR, aR in cands[:4]:
    xc = np.array([pL, aL, pR, aR, 0.0, 0.0])
    wc = obs0.copy()
    for it in range(10):
        zc, dzp, dza = motor_basis(xc[0], xc[1], xc[2], xc[3])
        M = L_w + xc[4] * G_w[0] + xc[5] * G_w[1]
        err = y0 - M @ zc
        J6[:, 0] = M[:, :6] @ dzp[0]
        J6[:, 1] = M[:, :6] @ dza[0]
        J6[:, 2] = M[:, 6:] @ dzp[1]
        J6[:, 3] = M[:, 6:] @ dza[1]
        J6[:, 4] = G_w[0] @ zc
        J6[:, 5] = G_w[1] @ zc
        H6, g6, r_p, _ = schur_project(J6, err, wc)
        wc = obs0 / (1.0 + (r_p / resid_scale / (3.0 if it < 4 else 2.5)) ** 2)
        H6, g6, r_p, _ = schur_project(J6, err, wc)
        dx = np.linalg.solve(
            H6 + np.diag([0.2, 1.0, 0.2, 1.0, 0.12, 0.12]),
            g6 - np.array([0.0, 0.3 * (xc[1] - 0.95), 0.0, 0.3 * (xc[3] - 0.95), 0.12 * xc[4], 0.12 * xc[5]]),
        )
        xc += np.clip(dx, -0.5, 0.5)
        xc[1] = np.clip(xc[1], 0.5, 1.35)
        xc[3] = np.clip(xc[3], 0.5, 1.35)
        xc[4:6] = np.clip(xc[4:6], -4.25, 4.25)
    cost = float(np.sum(obs0 * np.minimum((r_p / resid_scale) ** 2, 9.0)))
    if cost < best_cost:
        best_cost = cost
        best_x0 = xc.copy()

# 12-dim causal kinematic state: [phi_L, om_L, amp_L, damp_L, phi_R, om_R, amp_R, damp_R, dx, vx, dy, vy]
x = np.array([
    best_x0[0], 2.0 * np.pi * 1.05, best_x0[1], 0.0,
    best_x0[2], 2.0 * np.pi * 1.05, best_x0[3], 0.0,
    best_x0[4], 0.0, best_x0[5], 0.0,
], dtype=np.float64)
P = np.diag([
    0.08, (2.0 * np.pi * 0.45) ** 2, 0.05, 0.3,
    0.08, (2.0 * np.pi * 0.45) ** 2, 0.05, 0.3,
    0.6, 8.0, 0.6, 8.0,
])

F_mat = np.eye(12)
F_mat[0, 1] = dt
F_mat[4, 5] = dt
F_mat[1, 1] = 0.992; F_mat[1, 5] = 0.008
F_mat[5, 5] = 0.992; F_mat[5, 1] = 0.008
F_mat[2, 3] = dt; F_mat[3, 3] = 0.95
F_mat[6, 7] = dt; F_mat[7, 7] = 0.95
F_mat[8, 9] = dt; F_mat[9, 9] = 0.96
F_mat[10, 11] = dt; F_mat[11, 11] = 0.96

Q_base = np.zeros((12, 12))
q_phi = q_cwa_2(2.6)
q_amp = q_cwa_2(0.16)
q_cap = q_cwa_2(14.0)
Q_base[0:2, 0:2] = q_phi; Q_base[4:6, 4:6] = q_phi
Q_base[0:2, 4:6] = 0.78 * q_phi; Q_base[4:6, 0:2] = 0.78 * q_phi
Q_base[2:4, 2:4] = q_amp; Q_base[6:8, 6:8] = q_amp
Q_base[8:10, 8:10] = q_cap; Q_base[10:12, 10:12] = q_cap
Q_base += np.diag([1e-10] * 12)

obs_idx = np.array([0, 2, 4, 6, 8, 10])
z_out = np.empty((n, 12), dtype=np.float64)
d_out = np.empty((n, 2), dtype=np.float64)
z_out[0] = motor_basis(x[0], x[2], x[4], x[6])[0]
d_out[0] = x[[8, 10]]

bias_fast = np.zeros(59)
bias_slow = np.zeros(59)
var_ewma = np.ones(59)
gain_num = np.full(59, 40.0)
gain_den = np.full(59, 40.0)

M0 = L_w + x[8] * G_w[0] + x[10] * G_w[1]
_, _, rp0, _ = schur_project(L_w[:, :1], y0 - M0 @ z_out[0], obs0)
u0 = np.where(valid[0], rp0 / resid_scale, 0.0)
bias_fast = np.where(valid[0], 0.25 * np.clip(u0, -8.0, 8.0), 0.0)
var_ewma = np.where(valid[0], 0.75 + 0.25 * np.minimum(u0 ** 2, 25.0), 1.0)

H_obs_12 = np.zeros((12, 12))
lim = np.array([0.35, 3.0, 0.25, 3.0, 0.35, 3.0, 0.25, 3.0, 3.6, 55.0, 3.6, 55.0])
in_bank_drop = False
drop_len = 0
slip_cooldown = 0
H_cum = np.zeros((2, 2))
g_cum = np.zeros(2)

for t in range(1, n):
    obs_mask = valid[t]
    obs_f = obs_mask.astype(np.float64)
    n_obs = int(np.sum(obs_mask))

    x_pred = F_mat @ x
    if n_obs <= 16:
        x_pred[9] *= 0.90; x_pred[11] *= 0.90
        x_pred[3] *= 0.90; x_pred[7] *= 0.90
        gap_p = x_pred[4] - x_pred[0] - np.pi
        if abs(gap_p) > 0.44:
            corr = 0.5 * (gap_p - np.clip(gap_p, -0.44, 0.44))
            x_pred[0] += corr; x_pred[4] -= corr
    P_pred = F_mat @ P @ F_mat.T + Q_base

    if n_obs <= 15:
        in_bank_drop = True
        drop_len += 1
        x, P = x_pred, P_pred
        x[2] = np.clip(x[2], 0.5, 1.35); x[6] = np.clip(x[6], 0.5, 1.35)
        x[8] = np.clip(x[8], -4.25, 4.25); x[10] = np.clip(x[10], -4.25, 4.25)
        bias_fast *= 0.95; bias_slow *= 0.97
        var_ewma = 0.96 * var_ewma + 0.04
        z_out[t] = motor_basis(x[0], x[2], x[4], x[6])[0]
        d_out[t] = x[[8, 10]]
        continue

    g_est = gain_num / np.maximum(gain_den, 1e-6)
    rel_var = 1.0 / (1.0 + (np.maximum(0.0, var_ewma - 1.9) / 1.3) ** 2)
    rel_bias = 1.0 / (1.0 + (np.maximum(0.0, np.abs(bias_fast) - 1.5) / 1.2) ** 2
                          + (np.maximum(0.0, np.abs(bias_slow) - 1.0) / 0.9) ** 2)
    rel_gain = 1.0 / (1.0 + (np.maximum(0.0, 0.82 - g_est) / 0.14) ** 4)
    w_prior = obs_f * rel_var * rel_bias * rel_gain
    if np.sum(w_prior > 0.25) < 18:
        w_prior = obs_f * np.maximum(0.25, rel_var * rel_bias * rel_gain)

    x_init = x_pred.copy()
    if in_bank_drop:
        in_bank_drop = False
        P_pred[0, 0] += 0.02 * min(drop_len, 30) / 20.0
        P_pred[4, 4] += 0.02 * min(drop_len, 30) / 20.0
        P_pred[8, 8] += 0.25; P_pred[10, 10] += 0.25
        drop_len = 0

    if slip_cooldown > 0:
        slip_cooldown -= 1
        P_pred[8, 8] += 0.6; P_pred[10, 10] += 0.6

    # Multi-frame 2-DOF coherent cap-slip GLRT + gait-transition detector
    slip_triggered = False
    if n_obs >= 20:
        zp, dzp, dza = motor_basis(x_pred[0], x_pred[2], x_pred[4], x_pred[6])
        Mp = L_w + x_pred[8] * G_w[0] + x_pred[10] * G_w[1]
        err_p = y_w[t] - Mp @ zp
        Jd = np.column_stack((G_w[0] @ zp, G_w[1] @ zp))
        _, _, r_base, _ = schur_project(Jd, err_p, w_prior)
        u_base = r_base / resid_scale
        # Mild Huber weight for GLRT sufficient statistics so sparse RC pops cannot fake a slip!
        w_glrt = w_prior * np.minimum(1.0, 2.8 / np.maximum(np.abs(u_base), 1e-12))
        Hd_t, gd_t, _, _ = schur_project(Jd, err_p, w_glrt)
        H_cum = 0.80 * H_cum + Hd_t
        g_cum = 0.80 * g_cum + gd_t
        dd_cum = np.linalg.solve(H_cum + 0.25 * np.eye(2), g_cum)
        glrt_stat = float(0.5 * (g_cum @ dd_cum))
        loss0 = huber_loss(u_base, w_prior, c=2.7)

        if glrt_stat > 11.0 and np.linalg.norm(dd_cum) > 0.45:
            # Verify spatial support on current or recent multi-frame step
            dd_c = np.clip(dd_cum, -4.25 - x_pred[[8, 10]], 4.25 - x_pred[[8, 10]])
            _, _, r_after, _ = schur_project(Jd, err_p - Jd @ dd_c, w_prior)
            loss1 = huber_loss(r_after / resid_scale, w_prior, c=2.7)
            if (loss0 - loss1) > 1.5 or glrt_stat > 18.0:
                slip_triggered = True
                slip_cooldown = 4
                H_cum.fill(0.0)
                g_cum.fill(0.0)
                P_pred[8, 8] += 7.0; P_pred[10, 10] += 7.0
                P_pred[9, 9] += 25.0; P_pred[11, 11] += 25.0
                x_init[8] = np.clip(x_pred[8] + dd_c[0], -4.25, 4.25)
                x_init[10] = np.clip(x_pred[10] + dd_c[1], -4.25, 4.25)
                x_init[9] *= 0.15; x_init[11] *= 0.15
        elif loss0 > 26.0:
            Jm = np.column_stack((Mp[:, :6] @ dzp[0], Mp[:, :6] @ dza[0],
                                  Mp[:, 6:] @ dzp[1], Mp[:, 6:] @ dza[1]))
            dm = np.zeros(4)
            w_m = w_prior.copy()
            for _ in range(2):
                Hm, gm, r_m, _ = schur_project(Jm, err_p - Jm @ dm, w_m)
                dm += np.linalg.solve(Hm + I_4, gm)
                w_m = w_prior / (1.0 + (r_m / resid_scale / 2.7) ** 2)
            _, _, r_ma, _ = schur_project(Jm, err_p - Jm @ dm, w_prior)
            loss_m = huber_loss(r_ma / resid_scale, w_prior, c=2.7)
            imp_m = int(np.sum((w_prior > 0.3) & (np.abs(u_base) - np.abs(r_ma / resid_scale) > 0.26)))
            if (loss0 - loss_m) > 14.0 and imp_m >= 11:
                P_pred[1, 1] += 0.25; P_pred[5, 5] += 0.25
                P_pred[2, 2] += 0.006; P_pred[6, 6] += 0.006
                P_pred[3, 3] += 0.18; P_pred[7, 7] += 0.18
    else:
        H_cum *= 0.80
        g_cum *= 0.80

    P_inv = np.linalg.inv(P_pred)
    xc = x_init.copy()

    r_final = np.zeros(59)
    for it in range(3):
        zc, dzp, dza = motor_basis(xc[0], xc[2], xc[4], xc[6])
        M = L_w + xc[8] * G_w[0] + xc[10] * G_w[1]
        err = y_w[t] - M @ zc
        J6[:, 0] = M[:, :6] @ dzp[0]; J6[:, 1] = M[:, :6] @ dza[0]
        J6[:, 2] = M[:, 6:] @ dzp[1]; J6[:, 3] = M[:, 6:] @ dza[1]
        J6[:, 4] = G_w[0] @ zc; J6[:, 5] = G_w[1] @ zc
        r_p = schur_project(J6, err, w_prior)[2] if it == 0 else r_final
        u = r_p / resid_scale
        w_rob = 1.0 / (1.0 + (u / 2.6) ** (2 if it == 0 else 4))
        w_eff = w_prior * w_rob
        if np.sum(w_eff) < 2.0:
            w_eff = obs_f / (1.0 + (u / 3.5) ** 2)
        H6, g6, r_final, _ = schur_project(J6, err, w_eff)
        H_obs_12.fill(0.0); H_obs_12[np.ix_(obs_idx, obs_idx)] = H6
        g12 = -P_inv @ (xc - x_pred)
        g12[obs_idx] += g6
        H12 = P_inv + H_obs_12
        gap = xc[4] - xc[0] - np.pi
        excess = gap - np.clip(gap, -0.45, 0.45)
        k_h = 80.0 if abs(excess) > 0.0 else 0.0
        gg = 0.20 * gap + k_h * excess; hh = 0.20 + k_h
        g12[0] += gg; g12[4] -= gg
        H12[0, 0] += hh; H12[4, 4] += hh; H12[0, 4] -= hh; H12[4, 0] -= hh
        dx = np.linalg.solve(H12 + I_12, g12)
        xc += min(1.0, 1.0 / max(1.0, np.max(np.abs(dx) / lim))) * dx
        xc[2] = np.clip(xc[2], 0.5, 1.35); xc[6] = np.clip(xc[6], 0.5, 1.35)
        xc[8] = np.clip(xc[8], -4.25, 4.25); xc[10] = np.clip(xc[10], -4.25, 4.25)
        xc[1] = np.clip(xc[1], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)
        xc[5] = np.clip(xc[5], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)

    zc, dzp, dza = motor_basis(xc[0], xc[2], xc[4], xc[6])
    M = L_w + xc[8] * G_w[0] + xc[10] * G_w[1]
    s_mot = M @ zc
    err = y_w[t] - s_mot
    J6[:, 0] = M[:, :6] @ dzp[0]; J6[:, 1] = M[:, :6] @ dza[0]
    J6[:, 2] = M[:, 6:] @ dzp[1]; J6[:, 3] = M[:, 6:] @ dza[1]
    J6[:, 4] = G_w[0] @ zc; J6[:, 5] = G_w[1] @ zc
    u = r_final / resid_scale
    w_eff = w_prior / (1.0 + (u / 2.6) ** 4)
    H6, _, r_post, bg_post = schur_project(J6, err, w_eff)
    H_obs_12.fill(0.0); H_obs_12[np.ix_(obs_idx, obs_idx)] = H6
    H_tot = P_inv + H_obs_12
    gap = xc[4] - xc[0] - np.pi
    hh = 0.20 + (80.0 if abs(gap) > 0.45 else 0.0)
    H_tot[0, 0] += hh; H_tot[4, 4] += hh; H_tot[0, 4] -= hh; H_tot[4, 0] -= hh
    P = np.linalg.inv(H_tot + I_12)
    P = 0.5 * (P + P.T)
    if slip_triggered:
        xc[9] *= 0.25; xc[11] *= 0.25
    x = xc

    u_post = r_post / resid_scale
    med_u = float(np.median(np.abs(u_post[obs_mask])))
    if n_obs >= 22 and med_u < 2.2:
        u_clip = np.clip(u_post, -12.0, 12.0)
        bias_fast = np.where(obs_mask, 0.70 * bias_fast + 0.30 * u_clip, 0.94 * bias_fast)
        bias_slow = np.where(obs_mask, 0.92 * bias_slow + 0.08 * u_clip, 0.96 * bias_slow)
        var_ewma = np.where(obs_mask, 0.90 * var_ewma + 0.10 * np.minimum(u_post ** 2, 36.0),
                            0.95 * var_ewma + 0.05)
        s_hat = s_mot + B_w @ bg_post
        clean_for_gain = obs_mask & (np.abs(bias_fast) < 3.5) & (np.abs(u_post) < 8.0)
        sh_c = np.clip(s_hat, -18.0, 18.0)
        yw_c = np.clip(y_w[t], -18.0, 18.0)
        gain_num = np.where(clean_for_gain, 0.92 * gain_num + 0.08 * (sh_c * yw_c + 2.0),
                            0.96 * gain_num + 0.04 * 40.0)
        gain_den = np.where(clean_for_gain, 0.92 * gain_den + 0.08 * (sh_c * sh_c + 2.0),
                            0.96 * gain_den + 0.04 * 40.0)
    else:
        bias_fast *= 0.95; bias_slow *= 0.97
        var_ewma = 0.96 * var_ewma + 0.04
        gain_num = 0.97 * gain_num + 0.03 * 40.0
        gain_den = 0.97 * gain_den + 0.03 * 40.0

    z_out[t] = motor_basis(x[0], x[2], x[4], x[6])[0]
    d_out[t] = x[[8, 10]]

return z_out, d_out
