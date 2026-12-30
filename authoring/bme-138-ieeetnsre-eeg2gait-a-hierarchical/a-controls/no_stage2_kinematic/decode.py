# Exact causal 10-tap hierarchical graph inversion WITHOUT Stage-2 kinematic filtering
# or discrete-time multi-step braking viability safety barrier.
n = len(tokens)
if n == 0:
    return np.empty((0, 6), dtype=np.float64)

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
        pred = np.einsum('fc,cf->f', R_sp, U + 0.5 * (G1 + G2b))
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

c = z_rec.reshape(n, 2, 3, 2)
h3 = np.arange(1, 4, dtype=np.float64)
ph = np.arctan2(c[..., 1], c[..., 0])
ang = ph[..., 0].copy()
for _ in range(4):
    dph = ph - ang[..., None] * h3
    ang += np.sum(np.sin(dph) * h3, axis=2) / 14.0
dph = ph - ang[..., None] * h3
amp = np.clip(np.mean(np.cos(dph) * np.linalg.norm(c, axis=-1), axis=2), 0.5, 1.35)
ph4 = ang[:, :, None] * np.arange(1, 5, dtype=np.float64)
f4 = np.stack((np.cos(ph4), np.sin(ph4)), axis=-1).reshape(n, 2, 8)
return (atlas[:, 0] + amp[:, :, None] * np.einsum('nsk,skj->nsj', f4, atlas[:, 1:])).reshape(n, 6)
