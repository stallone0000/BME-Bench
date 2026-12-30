# Upgraded 1-step-at-a-time causal Stage-2 inverter using exact LayerNorm+ELU+residual
# analytic Jacobian & 4-DOF harmonic projection + 3rd-order viability.
# Demonstrates mathematically that 1-step algebraic causal inversion diverges on
# the non-minimum-phase firstLayer even with exact LayerNorm+ELU+residual differentiation!
n = len(tokens)
if n == 0:
    return np.empty((0, 6), dtype=np.float64)

dt = 0.01
H_fir = graph.firstLayer[1].weight.detach().numpy()[:, 0, 0, :].astype(np.float64)
h0 = H_fir[:, 9]
h_past_T = H_fir[:, :9].T
b_fir = graph.firstLayer[1].bias.detach().numpy().astype(np.float64)
adj = graph.get_adj(self_loop=True).detach().numpy().astype(np.float64)
adj1, adj2 = np.ascontiguousarray(adj[0]), np.ascontiguousarray(adj[1])
adj1_T, adj2_T = np.ascontiguousarray(adj1.T), np.ascontiguousarray(adj2.T)
R_sp = graph.spatialLayer.weight.detach().numpy()[:, 0, :, 0].astype(np.float64)

def get_gc(gc):
    has_norm = hasattr(gc.norm, 'weight') and gc.norm.weight is not None
    nw = gc.norm.weight.detach().numpy().astype(np.float64) if has_norm else np.ones(12)
    nb = gc.norm.bias.detach().numpy().astype(np.float64) if has_norm else np.zeros(12)
    eps = float(gc.norm.eps) if has_norm else 1e-5
    return (gc.linear.weight.detach().numpy().astype(np.float64),
            gc.linear.bias.detach().numpy().astype(np.float64), nw, nb, eps, has_norm, isinstance(gc.act, nn.ELU))

p1 = get_gc(graph.GE1.layers[0]); p2a = get_gc(graph.GE2.layers[0]); p2b = get_gc(graph.GE2.layers[1])
d_sc = 1.5 if getattr(graph.GE2, 'residual', False) else 1.0
L = np.ascontiguousarray(lead.astype(np.float64))
n_ch = L.shape[0]
dOut_const = np.zeros((12, n_ch, 12), dtype=np.float64)
dOut_const[np.arange(12), :, np.arange(12)] = R_sp

def gc_fwd(X, A, params):
    W, b, nw, nb, eps, has_norm, is_elu = params
    Z = (A @ X) @ W.T + b
    if has_norm:
        mu = Z.mean(axis=-1, keepdims=True)
        inv_s = 1.0 / np.sqrt(((Z - mu) ** 2).mean(axis=-1, keepdims=True) + eps)
        Nn = (Z - mu) * inv_s; Y = Nn * nw + nb
    else:
        inv_s = np.ones_like(Z); Nn = Z; Y = Z
    Out = np.where(Y > 0.0, Y, np.expm1(np.minimum(Y, 0.0))) if is_elu else np.maximum(Y, 0.0)
    return Out, (inv_s, Nn, Y)

def gc_vjp(dO, cache, AT, params):
    W, _, nw, _, _, has_norm, is_elu = params
    inv_s, Nn, Y = cache
    ad = np.where(Y > 0.0, 1.0, np.exp(np.minimum(Y, 0.0))) if is_elu else (Y > 0.0).astype(np.float64)
    if has_norm:
        dN = dO * (ad * nw)[None, :, :]
        dZ = (dN - dN.mean(axis=-1, keepdims=True) - Nn[None, :, :] * (dN * Nn[None, :, :]).mean(axis=-1, keepdims=True)) * inv_s[None, :, :]
    else:
        dZ = dO * ad[None, :, :]
    return (AT @ (dZ @ W).transpose(1, 0, 2).reshape(n_ch, 144)).reshape(n_ch, 12, 12).transpose(1, 0, 2)

h3 = np.arange(1, 4, dtype=np.float64)
def motor4(p):
    ph = p[:2, None] * h3[None, :]
    c, s = np.cos(ph), np.sin(ph)
    w = np.stack((c, s), axis=-1).reshape(2, 6)
    dv = (np.stack((-s, c), axis=-1) * h3[None, :, None]).reshape(2, 6)
    z = (p[2:, None] * w).reshape(12)
    dz = np.zeros((12, 4))
    dz[:6, 0] = p[2] * dv[0]; dz[6:, 1] = p[3] * dv[1]
    dz[:6, 2] = w[0]; dz[6:, 3] = w[1]
    return z, dz

def eval_frame_1step(u_hist, p4):
    zt, dz = motor4(p4)
    U = u_hist + (L @ zt)[:, None] * h0[None, :]
    G1, c1 = gc_fwd(U, adj1, p1); G2a, c2a = gc_fwd(U, adj2, p2a); G2b, c2b = gc_fwd(G2a, adj2, p2b)
    tok = np.sum(R_sp * (d_sc * U + 0.5 * (G1 + G2b)).T, axis=1)
    dU = d_sc * dOut_const + 0.5 * gc_vjp(dOut_const, c1, adj1_T, p1) + gc_vjp(0.5 * gc_vjp(dOut_const, c2b, adj2_T, p2b), c2a, adj2_T, p2a)
    Jz = (dU @ h0) @ L
    return tok, Jz @ dz, zt

M_buf = np.zeros((n_ch, 9), dtype=np.float64)
p_cur = np.array([0.0, np.pi, 0.95, 0.95])
p_est = np.empty((n, 4), dtype=np.float64)
for ti in range(n):
    u_hist = M_buf @ h_past_T + b_fir[None, :]
    pf = p_cur.copy()
    if ti == 0:
        # Coarse grid init at t=0
        best_e = np.inf
        for k in range(8):
            pt = np.array([k * np.pi / 4.0, k * np.pi / 4.0 + np.pi, 0.95, 0.95])
            for _ in range(6):
                pr, J4, _ = eval_frame_1step(u_hist, pt)
                res = tokens[0] - pr
                pt += np.clip(np.linalg.solve(J4.T @ J4 + 1e-4 * np.eye(4), J4.T @ res), -0.4, 0.4)
                pt[2:] = np.clip(pt[2:], 0.45, 1.40)
            er = float(np.sum((tokens[0] - eval_frame_1step(u_hist, pt)[0]) ** 2))
            if er < best_e:
                best_e = er; pf = pt.copy()
    else:
        for _ in range(6):
            pr, J4, _ = eval_frame_1step(u_hist, pf)
            res = tokens[ti] - pr
            if np.max(np.abs(res)) < 1e-6:
                break
            pf += np.clip(np.linalg.solve(J4.T @ J4 + 1e-5 * np.eye(4), J4.T @ res), -0.45, 0.45)
            pf[2:] = np.clip(pf[2:], 0.45, 1.40)
    _, _, zt = eval_frame_1step(u_hist, pf)
    p_est[ti] = pf
    p_cur = pf
    M_buf[:, :-1] = M_buf[:, 1:]
    M_buf[:, -1] = L @ zt

h4 = np.arange(1, 5, dtype=np.float64)
ph4 = p_est[:, :2, None] * h4[None, None, :]
f4 = np.stack((np.cos(ph4), np.sin(ph4)), axis=-1).reshape(n, 2, 8)
a_raw = (atlas[:, 0] + p_est[:, 2:, None] * np.einsum('nsk,skj->nsj', f4, atlas[:, 1:])).reshape(n, 6)
return np.clip(a_raw, np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0]), np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0]))
