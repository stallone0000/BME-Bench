
import itertools
import math
import numpy as np
import torch

BRIDGE_PERMS = np.array([
    [ 1.0,  1.0, -1.0, -1.0],
    [ 1.0, -1.0,  1.0, -1.0],
    [ 1.0, -1.0, -1.0,  1.0],
    [-1.0,  1.0,  1.0, -1.0],
    [-1.0,  1.0, -1.0,  1.0],
    [-1.0, -1.0,  1.0,  1.0],
], dtype=np.float64)

IDX5 = np.array(list(itertools.product(range(6), repeat=5)), dtype=np.int32)
STATES5 = BRIDGE_PERMS[IDX5].reshape(7776, 20)
SUMS5 = STATES5.reshape(7776, 5, 4).sum(axis=1)
UNIQ_SUMS, INV_IDX = np.unique(SUMS5, axis=0, return_inverse=True)
SUM_MASKS = [np.where(INV_IDX == u)[0] for u in range(len(UNIQ_SUMS))]


def sim_batch(model, batch, edits):
    hist = torch.as_tensor(batch['history'], dtype=torch.float64)
    cal = torch.as_tensor(batch['calendar'], dtype=torch.int64)
    cond = torch.as_tensor(batch['condition'], dtype=torch.float64)
    ed = torch.as_tensor(edits, dtype=torch.float64)
    n, t_tot, _ = ed.shape
    nan_e = torch.full((n, 8), float('nan'), dtype=torch.float64)
    cpu = torch.device('cpu')
    seq = hist
    outs = []
    with torch.no_grad():
        for t in range(t_tot):
            win = seq[:, t:t+6, :]
            xm = torch.isnan(win)
            x = torch.where(xm, torch.zeros_like(win), win)
            d = {k: cal[:, t:t+6, i] for i, k in enumerate(('year', 'month', 'day', 'time'))}
            nd = {k: cal[:, 6+t:7+t, i] for i, k in enumerate(('year', 'month', 'day', 'time'))}
            y_un, _ = model.inference_edit(nan_e, x, xm, d, nd, cond[:, t, :], True, device=cpu)
            y_new = y_un.clone()
            y_new[:, :3] = y_un[:, :3] * torch.exp(ed[:, t, :])
            seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
            outs.append(y_new)
    return torch.stack(outs, dim=1).numpy().astype(np.float64, copy=False)


def analyzer_pair_and_jac(Y_p, mix_p, ch_p, ret_p, up_p, el_p, ex_p, valve_p, use_surface=True):
    """Exact analytical forward + tangent Jacobian dL/dY_p for a pair."""
    T = Y_p.shape[1]
    M = mix_p.shape[1]
    H = np.ones((2, 8), dtype=np.float64)
    W = np.full((2, 8), 0.225, dtype=np.float64)
    # Sensitivities dH/dY and dW/dY w.r.t. (2, T, 8) -> keep per-lab (2, 2, T) since labs don't mix!
    dH = np.zeros((2, 8, 2, T), dtype=np.float64)
    dW = np.zeros((2, 8, 2, T), dtype=np.float64)
    L = np.zeros((2, M), dtype=np.float64)
    dL_dYc = np.zeros((2, M, 2, T), dtype=np.float64)  # wrt Y_p[:, :, c]

    for m in range(M):
        t = m // 5
        c = int(ch_p[0, m])
        F0 = float(np.dot(mix_p[0, m, :T], Y_p[0, :, c]))
        F1 = float(np.dot(mix_p[1, m, :T], Y_p[1, :, c]))
        dF0 = np.zeros((2, T), dtype=np.float64); dF0[0] = mix_p[0, m, :T]
        dF1 = np.zeros((2, T), dtype=np.float64); dF1[1] = mix_p[1, m, :T]
        if valve_p[t]:
            Fs0, Fs1 = F1, F0
            dFs0, dFs1 = dF1, dF0
        else:
            Fs0, Fs1 = F0, F1
            dFs0, dFs1 = dF0, dF1

        r0, r1 = float(ret_p[0, m]), float(ret_p[1, m])
        V0 = r0 * H[0, c] + (1.0 - r0) * Fs0
        V1 = r1 * H[1, c] + (1.0 - r1) * Fs1
        dV0 = r0 * dH[0, c] + (1.0 - r0) * dFs0
        dV1 = r1 * dH[1, c] + (1.0 - r1) * dFs1

        if use_surface:
            u0, u1 = float(up_p[0, m]), float(up_p[1, m])
            e0, e1 = float(el_p[0, m]), float(el_p[1, m])
            w0, w1 = W[0, c], W[1, c]
            fV0 = V0 / (1.0 + V0); dfV0 = 1.0 / ((1.0 + V0) ** 2)
            fV1 = V1 / (1.0 + V1); dfV1 = 1.0 / ((1.0 + V1) ** 2)
            cap0 = u0 * (1.0 - w0 / 0.45) * fV0
            cap1 = u1 * (1.0 - w1 / 0.45) * fV1
            dcap0 = u0 * ((1.0 - w0 / 0.45) * dfV0 * dV0 - (fV0 / 0.45) * dW[0, c])
            dcap1 = u1 * ((1.0 - w1 / 0.45) * dfV1 * dV1 - (fV1 / 0.45) * dW[1, c])
            rel0 = e0 * w0; drel0 = e0 * dW[0, c]
            rel1 = e1 * w1; drel1 = e1 * dW[1, c]
            Wn0 = w0 + cap0 - rel0; dWn0 = dW[0, c] + dcap0 - drel0
            Wn1 = w1 + cap1 - rel1; dWn1 = dW[1, c] + dcap1 - drel1
            Hn0 = V0 - cap0 + rel0; dHn0 = dV0 - dcap0 + drel0
            Hn1 = V1 - cap1 + rel1; dHn1 = dV1 - dcap1 + drel1
        else:
            Wn0, Wn1 = W[0, c], W[1, c]
            dWn0, dWn1 = dW[0, c], dW[1, c]
            Hn0, Hn1 = V0, V1
            dHn0, dHn1 = dV0, dV1

        ex = float(ex_p[0, m])
        R0 = (1.0 - ex) * Hn0 + ex * Hn1
        R1 = (1.0 - ex) * Hn1 + ex * Hn0
        dR0 = (1.0 - ex) * dHn0 + ex * dHn1
        dR1 = (1.0 - ex) * dHn1 + ex * dHn0
        L[0, m] = math.log(max(R0, 1e-12))
        L[1, m] = math.log(max(R1, 1e-12))
        dL_dYc[0, m] = dR0 / max(R0, 1e-12)
        dL_dYc[1, m] = dR1 / max(R1, 1e-12)
        H[0, c], H[1, c] = Hn0, Hn1
        W[0, c], W[1, c] = Wn0, Wn1
        dH[0, c], dH[1, c] = dHn0, dHn1
        dW[0, c], dW[1, c] = dWn0, dWn1
    return L, dL_dYc


def build_J_pair(dL_dYc, ch_p, dY_dU_pair):
    """Assemble (2*M, 6*T) Jacobian dL/dU_pair."""
    _, M, _, T = dL_dYc.shape
    J = np.zeros((2 * M, 6 * T), dtype=np.float64)
    for m in range(M):
        c = int(ch_p[0, m])
        # dY_dU_pair: (2, 3*T, T, 8)
        for port in range(2):
            row = port * M + m
            # port 0 patient
            J[row, :3*T] = np.einsum('t,kt->k', dL_dYc[port, m, 0], dY_dU_pair[0, :, :, c])
            J[row, 3*T:] = np.einsum('t,kt->k', dL_dYc[port, m, 1], dY_dU_pair[1, :, :, c])
    return J


def compute_dY_dU(model, batch, U_hat):
    N, T, _ = U_hat.shape
    Y0 = sim_batch(model, batch, U_hat)
    eps = 1e-4
    dY = np.zeros((N, 3 * T, T, 8), dtype=np.float64)
    for idx in range(3 * T):
        ti, ji = divmod(idx, 3)
        Up = U_hat.copy()
        Up[:, ti, ji] += eps
        dY[:, idx] = (sim_batch(model, batch, Up) - Y0) / eps
    return Y0, dY


def reconstruct_strong(model, batch, mode):
    """mode='ridge_single_coord' (Control 4) or 'joint_no_surface' (Control 5)."""
    N = batch['history'].shape[0]
    T = batch['condition'].shape[1]
    M = batch['channel'].shape[1]
    K = batch['bias'].shape[2]
    n_pairs = N // 2
    use_surface = (mode != 'joint_no_surface')

    U_hat = np.zeros((N, T, 3), dtype=np.float64)
    S_hat = np.zeros((n_pairs, K), dtype=np.float64)
    valves = np.zeros((n_pairs, T), dtype=bool)

    Y_cur, dY_dU = compute_dY_dU(model, batch, U_hat)

    for pair in range(n_pairs):
        p0, p1 = 2 * pair, 2 * pair + 1
        mix_p = batch['mix'][p0:p1+1]
        ch_p = batch['channel'][p0:p1+1]
        ret_p = batch['retain'][p0:p1+1]
        up_p = batch['uptake'][p0:p1+1]
        el_p = batch['elute'][p0:p1+1]
        ex_p = batch['exchange'][p0:p1+1]
        bias_p = batch['bias'][p0:p1+1]
        slope_p = batch['slope'][p0:p1+1]
        sig_p = batch['sigma'][p0:p1+1].reshape(-1)
        y_obs = batch['log_reading'][p0:p1+1].reshape(-1)
        Y_p = Y_cur[p0:p1+1]
        dY_p = dY_dU[p0:p1+1]

        F0 = batch['factor'][p0]
        F1 = batch['factor'][p1]
        Pcov = np.zeros((6 * T, 6 * T), dtype=np.float64)
        Pcov[:3*T, :3*T] = F0 @ F0.T
        Pcov[3*T:, 3*T:] = F1 @ F1.T
        Pprec = np.zeros((6 * T, 6 * T), dtype=np.float64)
        Pprec[:3*T, :3*T] = np.linalg.inv(F0 @ F0.T)
        Pprec[3*T:, 3*T:] = np.linalg.inv(F1 @ F1.T)

        # Sequential per-block valve search (4 visits per release block -> <= 16 states each)
        n_blocks = (T + 3) // 4
        v_pair = np.zeros(T, dtype=bool)
        for blk in range(n_blocks):
            t_start = 4 * blk
            t_end = min(T, t_start + 4)
            n_bits = t_end - t_start
            m_end = 5 * t_end
            k_end = min(K, 48 * (blk + 1)) if K >= 48 * (blk + 1) else K
            best_ll = -1e18
            best_v = v_pair.copy()
            for bits in range(1 << n_bits):
                v_try = v_pair.copy()
                for b_i in range(n_bits):
                    v_try[t_start + b_i] = bool((bits >> b_i) & 1)
                L0_b, dL_b = analyzer_pair_and_jac(
                    Y_p[:, :t_end], mix_p[:, :m_end, :t_end], ch_p[:, :m_end],
                    ret_p[:, :m_end], up_p[:, :m_end], el_p[:, :m_end], ex_p[:, :m_end],
                    v_try[:t_end], use_surface=use_surface
                )
                J_b = build_J_pair(dL_b, ch_p[:, :m_end], dY_p[:, :3*t_end, :t_end])
                # Note: select sub-prior
                Pc_b = np.zeros((6 * t_end, 6 * t_end))
                Pc_b[:3*t_end, :3*t_end] = Pcov[:3*t_end, :3*t_end]
                Pc_b[3*t_end:, 3*t_end:] = Pcov[3*T:3*T+3*t_end, 3*T:3*T+3*t_end]
                D_b = (bias_p[:, :m_end, :k_end] + L0_b[:, :, None] * slope_p[:, :m_end, :k_end]).reshape(2 * m_end, k_end)
                sig_b = batch['sigma'][p0:p1+1, :m_end].reshape(-1)
                yb = batch['log_reading'][p0:p1+1, :m_end].reshape(-1)
                C_v = J_b @ Pc_b @ J_b.T + np.diag(sig_b ** 2) + D_b @ D_b.T
                z_v = yb - L0_b.reshape(-1)
                _, ld = np.linalg.slogdet(C_v)
                ll = -0.5 * (ld + float(z_v @ np.linalg.solve(C_v, z_v)))
                if ll > best_ll:
                    best_ll = ll
                    best_v = v_try.copy()
            v_pair = best_v
        valves[pair] = v_pair

        L0, dL = analyzer_pair_and_jac(
            Y_p, mix_p, ch_p, ret_p, up_p, el_p, ex_p, v_pair, use_surface=use_surface
        )
        L0_f = L0.reshape(-1)
        J = build_J_pair(dL, ch_p, dY_p)
        D_mat = (bias_p + L0[:, :, None] * slope_p).reshape(2 * M, K)
        C_marg = J @ Pcov @ J.T + np.diag(sig_p ** 2)
        C_inv = np.linalg.inv(C_marg)
        z = y_obs - L0_f

        if mode == 'ridge_single_coord':
            # Competent classical baseline: Ridge init + single-bridge coordinate Gibbs/mean-field sweeps
            A_s = D_mat.T @ C_inv @ D_mat + np.eye(K)
            S_cur = np.clip(np.linalg.solve(A_s, D_mat.T @ C_inv @ z), -1.0, 1.0)
            n_br = K // 4
            for _ in range(5):
                for b in range(n_br):
                    kb = 4 * b
                    St = S_cur.copy(); St[kb:kb+4] = 0.0
                    rb = z - D_mat @ St
                    Db = D_mat[:, kb:kb+4]
                    diff = rb[:, None] - Db @ BRIDGE_PERMS.T
                    ll = -0.5 * np.sum(diff * (C_inv @ diff), axis=0)
                    ll -= ll.max()
                    w = np.exp(ll); w /= w.sum()
                    S_cur[kb:kb+4] = w @ BRIDGE_PERMS
        else:
            # Joint two-bank sum-pair discrete solver per release block (but WITHOUT surface binding!)
            S_cur = np.zeros(K, dtype=np.float64)
            n_rel = K // 48
            if n_rel * 48 == K and M == 20 * n_rel:
                for rel in range(n_rel):
                    k0 = 48 * rel
                    m0 = 20 * rel
                    m1 = 20 * (rel + 1)
                    norms = np.array([np.linalg.norm(bias_p[:, m0:m1, k0+4*bi:k0+4*(bi+1)]) for bi in range(12)])
                    b0s = [bi for bi in range(6) if norms[bi] > 0.05]
                    b1s = [bi for bi in range(6, 12) if norms[bi] > 0.05]
                    wbs = [bi for bi in range(12) if norms[bi] <= 0.05]
                    if len(b0s) == 5 and len(b1s) == 5:
                        c0 = [k0 + 4*bi + q for bi in b0s for q in range(4)]
                        c1 = [k0 + 4*bi + q for bi in b1s for q in range(4)]
                        z_new = z - D_mat[:, :k0] @ S_cur[:k0] if rel > 0 else z
                        D0 = D_mat[:, c0].reshape(2 * M, 5, 4)
                        D1 = D_mat[:, c1].reshape(2 * M, 5, 4)
                        B0 = np.median(D0, axis=1)
                        B1 = np.median(D1, axis=1)
                        D0_i = (D0 - B0[:, None, :]).reshape(2 * M, 20)
                        D1_i = (D1 - B1[:, None, :]).reshape(2 * M, 20)
                        C_s_inv = np.linalg.inv(C_marg + D0_i @ D0_i.T + D1_i @ D1_i.T)
                        P0_s = UNIQ_SUMS @ B0.T
                        P1_s = UNIQ_SUMS @ B1.T
                        r0 = z_new[None, :] - P0_s
                        quad = (
                            np.sum((r0 @ C_s_inv) * r0, axis=1)[:, None]
                            + np.sum((P1_s @ C_s_inv) * P1_s, axis=1)[None, :]
                            - 2.0 * ((r0 @ C_s_inv) @ P1_s.T)
                        )
                        top_f = np.argsort(quad.ravel())[:6]
                        CD0 = C_inv @ D_mat[:, c0]; Q0 = D_mat[:, c0].T @ CD0
                        CD1 = C_inv @ D_mat[:, c1]; Q1 = D_mat[:, c1].T @ CD1
                        q5_0 = -0.5 * np.sum((STATES5 @ Q0) * STATES5, axis=1)
                        q5_1 = -0.5 * np.sum((STATES5 @ Q1) * STATES5, axis=1)
                        best_obj = 1e18
                        best_pair = None
                        for idx_f in top_f:
                            u0, u1 = divmod(int(idx_f), len(UNIQ_SUMS))
                            m0_i, m1_i = SUM_MASKS[u0], SUM_MASKS[u1]
                            s0_sub, s1_sub = STATES5[m0_i], STATES5[m1_i]
                            s1_c = s1_sub[0]
                            s0_c = s0_sub[np.argmax(s0_sub @ ((z_new - D_mat[:, c1] @ s1_c) @ CD0) + q5_0[m0_i])]
                            s1_c = s1_sub[np.argmax(s1_sub @ ((z_new - D_mat[:, c0] @ s0_c) @ CD1) + q5_1[m1_i])]
                            for _ in range(2):
                                s0_c = STATES5[np.argmax(STATES5 @ ((z_new - D_mat[:, c1] @ s1_c) @ CD0) + q5_0)]
                                s1_c = STATES5[np.argmax(STATES5 @ ((z_new - D_mat[:, c0] @ s0_c) @ CD1) + q5_1)]
                            rf = z_new - D_mat[:, c0] @ s0_c - D_mat[:, c1] @ s1_c
                            obj = float(rf @ (C_inv @ rf))
                            if obj < best_obj:
                                best_obj = obj
                                best_pair = (s0_c.copy(), s1_c.copy())
                        S_cur[c0] = best_pair[0]
                        S_cur[c1] = best_pair[1]
                        for wb in wbs:
                            kb = k0 + 4 * wb
                            St = S_cur.copy(); St[kb:kb+4] = 0.0
                            rw = z - D_mat @ St
                            Dw = D_mat[:, kb:kb+4]
                            diff = rw[:, None] - Dw @ BRIDGE_PERMS.T
                            ll = -0.5 * np.sum(diff * (C_inv @ diff), axis=0)
                            ll -= ll.max(); w = np.exp(ll); w /= w.sum()
                            S_cur[kb:kb+4] = w @ BRIDGE_PERMS
                    else:
                        A_s = D_mat.T @ C_inv @ D_mat + np.eye(K)
                        S_cur = np.clip(np.linalg.solve(A_s, D_mat.T @ C_inv @ z), -1.0, 1.0)
            else:
                A_s = D_mat.T @ C_inv @ D_mat + np.eye(K)
                S_cur = np.clip(np.linalg.solve(A_s, D_mat.T @ C_inv @ z), -1.0, 1.0)

        S_hat[pair] = S_cur
        dO_dL = (slope_p @ S_cur).reshape(-1)
        J_eff = (1.0 + dO_dL)[:, None] * J
        W_obs = np.diag(1.0 / (sig_p ** 2))
        res = y_obs - L0_f - D_mat @ S_cur
        u_sol = np.linalg.solve(Pprec + J_eff.T @ W_obs @ J_eff, J_eff.T @ W_obs @ res)
        U_hat[p0:p1+1] = np.clip(u_sol.reshape(2, T, 3), -0.55, 0.55)

    s_out = np.repeat(S_hat, 2, axis=0)
    return U_hat, s_out
