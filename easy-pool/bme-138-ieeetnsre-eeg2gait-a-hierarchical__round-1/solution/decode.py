# Strictly causal 10-tap hierarchical graph inversion, zero-lag kinematic filter,
# and discrete-time multi-step braking viability safety barrier.
n = len(tokens)
if n == 0:
    return np.empty((0, 6), dtype=np.float64)

dt = 0.01
H_fir = graph.firstLayer[1].weight.detach().numpy()[:, 0, 0, :].astype(np.float64)
b_fir = graph.firstLayer[1].bias.detach().numpy().astype(np.float64)
h0 = H_fir[:, 9]
h_past_T = H_fir[:, :9].T

adj = graph.get_adj(self_loop=True).detach().numpy().astype(np.float64)
adj1, adj2 = adj[0], adj[1]
W1_T = graph.GE1.layers[0].linear.weight.detach().numpy().astype(np.float64).T
b1 = graph.GE1.layers[0].linear.bias.detach().numpy().astype(np.float64)
W2a_T = graph.GE2.layers[0].linear.weight.detach().numpy().astype(np.float64).T
b2a = graph.GE2.layers[0].linear.bias.detach().numpy().astype(np.float64)
W2b = graph.GE2.layers[1].linear.weight.detach().numpy().astype(np.float64)
W2b_T = W2b.T
b2b = graph.GE2.layers[1].linear.bias.detach().numpy().astype(np.float64)
R_sp = graph.spatialLayer.weight.detach().numpy()[:, 0, :, 0].astype(np.float64)

L = lead.astype(np.float64)
A1_L = adj1 @ L
A2_L = adj2 @ L
direct_h0 = (R_sp @ L) * h0[:, None]
alpha1 = W1_T.T @ h0
alpha2a = W2a_T.T @ h0
W2b_scaled = W2b * alpha2a[None, :]
I_12 = 1e-9 * np.eye(12)

M_buf = np.zeros((59, 9), dtype=np.float64)
z_rec = np.empty((n, 12), dtype=np.float64)
z_prev = np.zeros(12, dtype=np.float64)

for t in range(n):
    u_hist = M_buf @ h_past_T + b_fir[None, :]
    zt = z_prev.copy()
    for _ in range(8):
        m_t = L @ zt
        U = u_hist + m_t[:, None] * h0[None, :]
        P1 = (adj1 @ U) @ W1_T + b1
        mask1 = (P1 > 0.0).astype(np.float64)
        G1 = P1 * mask1
        P2a = (adj2 @ U) @ W2a_T + b2a
        mask2a = (P2a > 0.0).astype(np.float64)
        G2a = P2a * mask2a
        P2b = (adj2 @ G2a) @ W2b_T + b2b
        mask2b = (P2b > 0.0).astype(np.float64)
        G2b = P2b * mask2b
        Out = U + 0.5 * (G1 + G2b)
        pred = np.einsum('fc,cf->f', R_sp, Out)
        res = tokens[t] - pred
        if np.max(np.abs(res)) < 1e-7:
            break
        J1 = ((0.5 * R_sp * mask1.T) @ A1_L) * alpha1[:, None]
        V2b_A2 = (0.5 * R_sp * mask2b.T) @ adj2
        J2 = (V2b_A2 * (W2b_scaled @ mask2a.T)) @ A2_L
        zt += np.linalg.solve(direct_h0 + J1 + J2 + I_12, res)
    z_rec[t] = zt
    z_prev = zt
    M_buf[:, :-1] = M_buf[:, 1:]
    M_buf[:, -1] = L @ zt

# Causal harmonic phase & excursion reconciliation
c = z_rec.reshape(n, 2, 3, 2)
h3 = np.arange(1, 4, dtype=np.float64)
ph = np.arctan2(c[..., 1], c[..., 0])
ang = ph[..., 0].copy()
for _ in range(4):
    dph = ph - ang[..., None] * h3
    ang += np.sum(np.sin(dph) * h3, axis=2) / 14.0
dph = ph - ang[..., None] * h3
amp_raw = np.clip(np.mean(np.cos(dph) * np.linalg.norm(c, axis=-1), axis=2), 0.5, 1.35)

# Causal zero-steady-state-lag alpha-beta kinematic filter
ang_f = np.empty_like(ang)
amp_f = np.empty_like(amp_raw)
ang_f[0] = ang[0]
amp_f[0] = amp_raw[0]
om = np.full(2, 2.0 * np.pi * 1.05)
damp = np.zeros(2)
for t in range(1, n):
    if t == 1:
        d0 = (ang[1] - ang[0] + np.pi) % (2.0 * np.pi) - np.pi
        om = np.clip(d0 / dt, 2.0 * np.pi * 0.55, 2.0 * np.pi * 1.65)
        ang_f[1] = ang_f[0] + om * dt
        amp_f[1] = np.clip(0.5 * (amp_raw[0] + amp_raw[1]), 0.5, 1.35)
        continue
    pred_p = ang_f[t - 1] + om * dt
    innov_p = (ang[t] - pred_p + np.pi) % (2.0 * np.pi) - np.pi
    alpha_p = 0.44 if t >= 10 else 0.58
    beta_p = 0.14 if t >= 10 else 0.25
    ang_f[t] = pred_p + alpha_p * innov_p
    om = np.clip(om + (beta_p / dt) * innov_p, 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)

    pred_a = amp_f[t - 1] + damp * dt
    innov_a = amp_raw[t] - pred_a
    amp_f[t] = np.clip(pred_a + 0.36 * innov_a, 0.5, 1.35)
    damp = 0.94 * (damp + (0.09 / dt) * innov_a)

h4 = np.arange(1, 5, dtype=np.float64)
ph4 = ang_f[:, :, None] * h4[None, None, :]
f4 = np.stack((np.cos(ph4), np.sin(ph4)), axis=-1).reshape(n, 2, 8)
a_raw = (atlas[:, 0] + amp_f[:, :, None] * np.einsum('nsk,skj->nsj', f4, atlas[:, 1:])).reshape(n, 6)

# Strictly causal discrete-time multi-step braking viability safety barrier
rom_min = np.array([-28.0, -6.0, -30.0, -28.0, -6.0, -30.0])
rom_max = np.array([ 54.0, 82.0,  24.0,  54.0, 82.0,  24.0])
r_min = rom_min + 1.0
r_max = rom_max - 1.0
v_lim = 610.0
a_lim = 10400.0
max_dv = a_lim * dt

a_safe = np.empty_like(a_raw)
a_safe[0] = np.clip(a_raw[0], r_min, r_max)
v_prev = np.zeros(6)

def max_safe_vel(dist_to_wall):
    if dist_to_wall <= 0.0:
        return 0.0
    s = 2.0 * dist_to_wall / (dt * max_dv)
    K = int(np.floor(0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * s))))
    rem = (dist_to_wall / dt - max_dv * K * (K + 1) / 2.0) / (K + 1)
    return min(v_lim, K * max_dv + max(0.0, rem))

for t in range(1, n):
    for j in range(6):
        lo_v = -v_lim
        hi_v = v_lim
        if t >= 2:
            lo_v = max(lo_v, v_prev[j] - max_dv)
            hi_v = min(hi_v, v_prev[j] + max_dv)
        hi_viab = max_safe_vel(r_max[j] - a_safe[t - 1, j])
        lo_viab = -max_safe_vel(a_safe[t - 1, j] - r_min[j])
        lo = max(lo_v, lo_viab)
        hi = min(hi_v, hi_viab)
        v_des = (a_raw[t, j] - a_safe[t - 1, j]) / dt
        v_new = float(np.clip(v_des, lo, hi)) if lo <= hi else float(np.clip(0.5 * (lo_viab + hi_viab), lo_v, hi_v))
        a_safe[t, j] = np.clip(a_safe[t - 1, j] + v_new * dt, rom_min[j], rom_max[j])
        v_prev[j] = (a_safe[t, j] - a_safe[t - 1, j]) / dt

return a_safe
