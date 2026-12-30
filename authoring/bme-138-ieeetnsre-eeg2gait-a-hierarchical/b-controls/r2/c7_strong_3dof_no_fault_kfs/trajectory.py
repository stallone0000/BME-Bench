import numpy as np
import torch
import torch.nn as nn
import torch.fft as fft

class Trajectory(nn.Module):

    def __init__(self, alpha=0.5, beta=0.1, epsilon=1e-05):
        super(Trajectory, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.epsilon = epsilon
        self.mse_loss = nn.MSELoss()

    def encouraging_loss(self, loss):
        reward = torch.log(1 - torch.exp(-loss) + self.epsilon)
        return loss + self.beta * reward

    def forward(self, pred, target):
        time_loss = self.mse_loss(pred, target)
        time_loss = self.encouraging_loss(time_loss)
        pred_freq = fft.fft(pred.to(torch.float32), dim=-1)
        target_freq = fft.fft(target.to(torch.float32), dim=-1)
        freq_loss = torch.mean(torch.abs(pred_freq - target_freq))
        freq_loss = self.encouraging_loss(freq_loss)
        total_loss = self.alpha * freq_loss + (1 - self.alpha) * time_loss
        return total_loss

    @staticmethod
    def decode(tokens, graph, lead, atlas):
        # BEGIN EDIT
        # Strictly causal augmented-state lag-IEKF for non-minimum-phase hierarchical
        # LayerNorm+ELU+residual SensorGraph inversion, coupled with a causal 6-step
        # triple-integrator MPC tracker and exact 3rd-order discrete-time braking viability barrier.
        n = len(tokens)
        if n == 0:
            return np.empty((0, 6), dtype=np.float64)

        dt = 0.01
        H_fir = graph.firstLayer[1].weight.detach().numpy()[:, 0, 0, :].astype(np.float64)
        H_lag = np.ascontiguousarray(H_fir[:, ::-1])  # (12, 10), col k = lag k
        b_fir = graph.firstLayer[1].bias.detach().numpy().astype(np.float64)
        adj = graph.get_adj(self_loop=True).detach().numpy().astype(np.float64)
        adj1 = np.ascontiguousarray(adj[0])
        adj2 = np.ascontiguousarray(adj[1])
        adj1_T = np.ascontiguousarray(adj1.T)
        adj2_T = np.ascontiguousarray(adj2.T)
        R_sp = graph.spatialLayer.weight.detach().numpy()[:, 0, :, 0].astype(np.float64)

        def get_gc(gc):
            has_norm = hasattr(gc.norm, 'weight') and gc.norm.weight is not None
            nw = gc.norm.weight.detach().numpy().astype(np.float64) if has_norm else np.ones(12, dtype=np.float64)
            nb = gc.norm.bias.detach().numpy().astype(np.float64) if has_norm else np.zeros(12, dtype=np.float64)
            eps = float(gc.norm.eps) if has_norm else 1e-5
            is_elu = isinstance(gc.act, nn.ELU)
            return (
                gc.linear.weight.detach().numpy().astype(np.float64),
                gc.linear.bias.detach().numpy().astype(np.float64),
                nw, nb, eps, has_norm, is_elu,
            )

        p1 = get_gc(graph.GE1.layers[0])
        p2a = get_gc(graph.GE2.layers[0])
        p2b = get_gc(graph.GE2.layers[1])
        ge2_res = bool(getattr(graph.GE2, 'residual', False))
        direct_scale = 1.5 if ge2_res else 1.0
        L = np.ascontiguousarray(lead.astype(np.float64))
        L_T = np.ascontiguousarray(L.T)
        n_ch = L.shape[0]

        def gc_fwd(X, A, params):
            W, b, nw, nb, eps, has_norm, is_elu = params
            Z = (A @ X) @ W.T + b
            if has_norm:
                mu = Z.mean(axis=-1, keepdims=True)
                inv_std = 1.0 / np.sqrt(((Z - mu) ** 2).mean(axis=-1, keepdims=True) + eps)
                Nn = (Z - mu) * inv_std
                Y = Nn * nw + nb
            else:
                inv_std = np.ones_like(Z)
                Nn = Z
                Y = Z
            Out = np.where(Y > 0.0, Y, np.expm1(np.minimum(Y, 0.0))) if is_elu else np.maximum(Y, 0.0)
            return Out, (inv_std, Nn, Y)

        dOut_const = np.zeros((12, n_ch, 12), dtype=np.float64)
        idx12 = np.arange(12)
        dOut_const[idx12, :, idx12] = R_sp

        def gc_vjp(dO, cache, AT, params):
            W, _, nw, _, _, has_norm, is_elu = params
            inv_std, Nn, Y = cache
            act_d = np.where(Y > 0.0, 1.0, np.exp(np.minimum(Y, 0.0))) if is_elu else (Y > 0.0).astype(np.float64)
            if has_norm:
                dN = dO * (act_d * nw)[None, :, :]
                dZ = (dN - dN.mean(axis=-1, keepdims=True) - Nn[None, :, :] * (dN * Nn[None, :, :]).mean(axis=-1, keepdims=True)) * inv_std[None, :, :]
            else:
                dZ = dO * act_d[None, :, :]
            dAX = dZ @ W
            return (AT @ dAX.transpose(1, 0, 2).reshape(n_ch, 144)).reshape(n_ch, 12, 12).transpose(1, 0, 2)

        # Augmented lag-buffer kinematic state (dim = 46):
        # [0:40]  p_0 .. p_9 where p_k = [phi_L(t-k), phi_R(t-k), r_L(t-k), r_R(t-k)]
        # [40:42] om_L, om_R (rad/s)
        # [42:44] dr_L, dr_R (1/s)
        # [44:46] dom_L, dom_R (rad/s^2)
        D = 46
        h3 = np.arange(1, 4, dtype=np.float64)

        def motor_batch(P_lags):
            K = P_lags.shape[0]
            ph = P_lags[:, :2, None] * h3[None, None, :]
            c, s = np.cos(ph), np.sin(ph)
            w = np.stack((c, s), axis=-1).reshape(K, 2, 6)
            dph = (np.stack((-s, c), axis=-1) * h3[None, None, :, None]).reshape(K, 2, 6)
            Z = (P_lags[:, 2:, None] * w).reshape(K, 12)
            dZ = np.zeros((K, 12, 4), dtype=np.float64)
            dZ[:, :6, 0] = P_lags[:, 2:3] * dph[:, 0, :]
            dZ[:, 6:, 1] = P_lags[:, 3:4] * dph[:, 1, :]
            dZ[:, :6, 2] = w[:, 0, :]
            dZ[:, 6:, 3] = w[:, 1, :]
            return Z, dZ

        def fwd_only_t0(p4):
            Z, _ = motor_batch(p4[None, :])
            U = b_fir[None, :] + (Z @ L_T).T * H_lag[:, 0:1].T
            G1, _ = gc_fwd(U, adj1, p1)
            G2a, _ = gc_fwd(U, adj2, p2a)
            G2b, _ = gc_fwd(G2a, adj2, p2b)
            return np.sum(R_sp * (direct_scale * U + 0.5 * (G1 + G2b)).T, axis=1)

        def fwd_and_jac(x_st, n_act):
            P_lags = x_st[:4 * n_act].reshape(n_act, 4)
            Z_lags, dZ_lags = motor_batch(P_lags)
            U = b_fir[None, :] + (Z_lags @ L_T).T @ H_lag[:, :n_act].T
            G1, c1 = gc_fwd(U, adj1, p1)
            G2a, c2a = gc_fwd(U, adj2, p2a)
            G2b, c2b = gc_fwd(G2a, adj2, p2b)
            Out = direct_scale * U + 0.5 * (G1 + G2b)
            tok = np.sum(R_sp * Out.T, axis=1)
            dU = (direct_scale * dOut_const
                  + 0.5 * gc_vjp(dOut_const, c1, adj1_T, p1)
                  + gc_vjp(0.5 * gc_vjp(dOut_const, c2b, adj2_T, p2b), c2a, adj2_T, p2a))
            dM = dU @ H_lag[:, :n_act]
            dZ_tok = dM.transpose(0, 2, 1) @ L
            H_obs = np.zeros((12, D), dtype=np.float64)
            for k in range(n_act):
                H_obs[:, 4 * k : 4 * (k + 1)] = dZ_tok[:, k, :] @ dZ_lags[k]
            return tok, H_obs

        # Frame 0 multi-start Gauss-Newton initialization accounting for LayerNorm+ELU zero-signal offset.
        tok_zero = fwd_only_t0(np.array([0.0, np.pi, 0.0, 0.0]))
        z0_rough = (tokens[0] - tok_zero) / np.where(np.abs(H_lag[:, 0]) > 1e-6, direct_scale * H_lag[:, 0], 1.0)
        pgrid = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        ph_g = pgrid[:, None] * h3[None, :]
        T_g = np.stack((np.cos(ph_g), np.sin(ph_g)), axis=-1).reshape(64, 6)
        scL = np.clip((T_g @ z0_rough[:6]) / 3.0, 0.5, 1.35)
        scR = np.clip((T_g @ z0_rough[6:]) / 3.0, 0.5, 1.35)
        cands = []
        for iL in range(64):
            eL = np.sum((z0_rough[:6] - scL[iL] * T_g[iL]) ** 2)
            for off in (-4, -2, 0, 2, 4):
                iR = (iL + 32 + off) % 64
                eR = np.sum((z0_rough[6:] - scR[iR] * T_g[iR]) ** 2)
                cands.append((eL + eR, pgrid[iL], pgrid[iL] + np.pi + off * (2.0 * np.pi / 64.0), scL[iL], scR[iR]))
        cands.sort(key=lambda item: item[0])

        best_err = np.inf
        best_p0 = np.array([0.0, np.pi, 0.95, 0.95], dtype=np.float64)
        x_tmp = np.zeros(D, dtype=np.float64)
        starts = [(c[1], c[2], c[3], c[4]) for c in cands[:3]] + [(k * np.pi / 2.0, k * np.pi / 2.0 + np.pi, 0.95, 0.95) for k in range(4)]
        for pL0, pR0, aL0, aR0 in starts:
            x_tmp[:4] = [pL0, pR0, aL0, aR0]
            for _ in range(10):
                pred, H_obs = fwd_and_jac(x_tmp, 1)
                J4 = H_obs[:, :4]
                res = tokens[0] - pred
                if np.max(np.abs(res)) < 1e-7:
                    break
                dp = np.linalg.solve(J4.T @ J4 + 1e-5 * np.eye(4), J4.T @ res)
                x_tmp[:4] += np.clip(dp, -0.45, 0.45)
                x_tmp[2:4] = np.clip(x_tmp[2:4], 0.45, 1.40)
            err0 = float(np.sum((tokens[0] - fwd_only_t0(x_tmp[:4])) ** 2))
            if err0 < best_err:
                best_err = err0
                best_p0 = x_tmp[:4].copy()

        x = np.zeros(D, dtype=np.float64)
        x[:4] = best_p0
        x[1] = x[0] + np.pi + ((x[1] - x[0] - np.pi + np.pi) % (2.0 * np.pi) - np.pi)
        for k in range(1, 10):
            x[4 * k : 4 * (k + 1)] = x[:4]
        x[40:42] = 2.0 * np.pi * 1.05

        F_tr = np.zeros((D, D), dtype=np.float64)
        for k in range(1, 10):
            F_tr[4 * k : 4 * (k + 1), 4 * (k - 1) : 4 * k] = np.eye(4)
        F_tr[0:4, 0:4] = np.eye(4)
        F_tr[0, 40] = dt
        F_tr[1, 41] = dt
        F_tr[2, 42] = dt
        F_tr[3, 43] = dt
        F_tr[0, 44] = 0.5 * dt * dt
        F_tr[1, 45] = 0.5 * dt * dt
        F_tr[40, 40] = 0.996
        F_tr[40, 41] = 0.004
        F_tr[40, 44] = dt
        F_tr[41, 41] = 0.996
        F_tr[41, 40] = 0.004
        F_tr[41, 45] = dt
        F_tr[42, 42] = 0.96
        F_tr[43, 43] = 0.96
        F_tr[44, 44] = 0.92
        F_tr[45, 45] = 0.92
        F_tr_T = np.ascontiguousarray(F_tr.T)

        Q = np.zeros((D, D), dtype=np.float64)
        Q[0, 0] = Q[1, 1] = (3.5e-4) ** 2
        Q[2, 2] = Q[3, 3] = (8.0e-4) ** 2
        Q[40, 40] = Q[41, 41] = (0.025) ** 2
        Q[40, 41] = Q[41, 40] = 0.65 * (0.025) ** 2
        Q[42, 42] = Q[43, 43] = (0.045) ** 2
        Q[44, 44] = Q[45, 45] = (0.90) ** 2
        Q[44, 45] = Q[45, 44] = 0.55 * (0.90) ** 2

        P = np.eye(D, dtype=np.float64) * 1e-4
        P[0, 0] = P[1, 1] = 0.015
        P[2, 2] = P[3, 3] = 0.015
        P[40, 40] = P[41, 41] = (2.0 * np.pi * 0.45) ** 2
        P[42, 42] = P[43, 43] = 0.4
        P[44, 44] = P[45, 45] = 3.0

        R_mat = 1.2e-4 * np.eye(12)
        I_D = np.eye(D)
        h4 = np.arange(1, 5, dtype=np.float64)
        h4_2 = h4 * h4

        def atlas_pv_acc(phi, om, dom, amp, damp):
            ph = phi[:, None] * h4[None, :]
            c, s = np.cos(ph), np.sin(ph)
            f0 = np.stack((c, s), axis=-1).reshape(2, 8)
            f1 = (np.stack((-s, c), axis=-1) * h4[None, :, None]).reshape(2, 8)
            f2 = (np.stack((-c, -s), axis=-1) * h4_2[None, :, None]).reshape(2, 8)
            g0 = np.einsum('sk,skj->sj', f0, atlas[:, 1:])
            g1 = np.einsum('sk,skj->sj', f1, atlas[:, 1:])
            g2 = np.einsum('sk,skj->sj', f2, atlas[:, 1:])
            a_p = (atlas[:, 0] + amp[:, None] * g0).reshape(6)
            v_p = (damp[:, None] * g0 + (amp * om)[:, None] * g1).reshape(6)
            acc_p = ((2.0 * damp * om + amp * dom)[:, None] * g1 + (amp * om * om)[:, None] * g2).reshape(6)
            return a_p, v_p, acc_p

        # Precompute 6-step causal triple-integrator MPC matrices.
        H_mpc = 6
        A1 = np.array([[1.0, dt, dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B1 = np.array([dt ** 3, dt ** 2, dt])
        Phi_s = np.zeros((3 * H_mpc, 3))
        Phi_u = np.zeros((3 * H_mpc, H_mpc))
        Ap = np.eye(3)
        for k in range(H_mpc):
            Ap = A1 @ Ap
            Phi_s[3 * k : 3 * (k + 1), :] = Ap
            for i in range(k + 1):
                Phi_u[3 * k : 3 * (k + 1), i] = np.linalg.matrix_power(A1, k - i) @ B1
        W_diag = np.tile([1.0, 1.5e-4, 1.0e-8], H_mpc)
        H_qp = Phi_u.T @ (W_diag[:, None] * Phi_u) + 2.0e-12 * np.eye(H_mpc)
        K_mpc = np.linalg.solve(H_qp, Phi_u.T * W_diag[None, :])
        L_qp = float(np.linalg.eigvalsh(H_qp)[-1])
        ks = np.arange(H_mpc, dtype=np.float64) * dt

        # Inner safety envelope maintaining >= 15% clearance on all 3rd-order biomechanical limits.
        p_lo = np.array([-20.5,  0.8, -22.5, -20.5,  0.8, -22.5])
        p_hi = np.array([ 46.5, 74.5,  20.5,  46.5, 74.5,  20.5])
        v_lim = 520.0
        a_lim = 8200.0
        j_lim = 198000.0
        dA = j_lim * dt

        def v_bm(acc):
            a_abs = abs(acc)
            m = int(a_abs // dA)
            return dt * (m * a_abs - 0.5 * dA * m * (m + 1))

        def peak_hi(p0, v0, acc0):
            p, v, acc = p0, v0, acc0
            pm = p
            for _ in range(32):
                if v <= 0.0 and acc <= 0.0:
                    break
                acc = max(-a_lim, acc - dA)
                v += acc * dt
                p += v * dt
                if p > pm:
                    pm = p
            return pm

        def peak_lo(p0, v0, acc0):
            p, v, acc = p0, v0, acc0
            pm = p
            for _ in range(32):
                if v >= 0.0 and acc >= 0.0:
                    break
                acc = min(a_lim, acc + dA)
                v += acc * dt
                p += v * dt
                if p < pm:
                    pm = p
            return pm

        def is_viable(p_pr, v_pr, acc_c, j):
            vc = v_pr + acc_c * dt
            pc = p_pr + vc * dt
            if pc < p_lo[j] or pc > p_hi[j]:
                return False, (1 if pc > p_hi[j] else -1)
            if vc > v_lim or (acc_c > 0.0 and vc + v_bm(acc_c) > v_lim):
                return False, 1
            if vc < -v_lim or (acc_c < 0.0 and vc - v_bm(acc_c) < -v_lim):
                return False, -1
            if peak_hi(pc, vc, acc_c) > p_hi[j]:
                return False, 1
            if peak_lo(pc, vc, acc_c) < p_lo[j]:
                return False, -1
            return True, 0

        out = np.empty((n, 6), dtype=np.float64)
        a0, _, _ = atlas_pv_acc(x[0:2], x[40:42], x[44:46], x[2:4], x[42:44])
        out[0] = np.clip(a0, p_lo, p_hi)
        v_prev = np.zeros(6)
        acc_prev = np.zeros(6)

        for ti in range(1, n):
            x_pred = F_tr @ x
            P_pred = F_tr @ P @ F_tr_T + Q
            n_act = min(ti + 1, 10)
            xc = x_pred.copy()
            pred, H_obs = fwd_and_jac(xc, n_act)
            res0 = tokens[ti] - pred
            HP = H_obs @ P_pred
            S_inn = HP @ H_obs.T + R_mat
            nis = float(res0 @ np.linalg.solve(S_inn, res0))
            if nis > 36.0:
                scale_q = min((nis - 36.0) / 36.0, 25.0)
                P_pred[0, 0] += scale_q * (3.0e-3) ** 2
                P_pred[1, 1] += scale_q * (3.0e-3) ** 2
                P_pred[2, 2] += scale_q * (4.0e-3) ** 2
                P_pred[3, 3] += scale_q * (4.0e-3) ** 2
                P_pred[40, 40] += scale_q * (0.12) ** 2
                P_pred[41, 41] += scale_q * (0.12) ** 2
                P_pred[42, 42] += scale_q * (0.18) ** 2
                P_pred[43, 43] += scale_q * (0.18) ** 2
                P_pred[44, 44] += scale_q * (2.5) ** 2
                P_pred[45, 45] += scale_q * (2.5) ** 2
                HP = H_obs @ P_pred
                S_inn = HP @ H_obs.T + R_mat
            K = np.linalg.solve(S_inn, HP).T
            xc = x_pred + K @ res0
            xc[2:4] = np.clip(xc[2:4], 0.48, 1.38)
            xc[40:42] = np.clip(xc[40:42], 2.0 * np.pi * 0.45, 2.0 * np.pi * 1.75)
            n_extra = 2 if ti < 15 else (1 if nis > 60.0 else 0)
            for _ in range(n_extra):
                pred, H_obs = fwd_and_jac(xc, n_act)
                innov = (tokens[ti] - pred) + H_obs @ (xc - x_pred)
                HP = H_obs @ P_pred
                S_inn = HP @ H_obs.T + R_mat
                K = np.linalg.solve(S_inn, HP).T
                xc = x_pred + K @ innov
                xc[2:4] = np.clip(xc[2:4], 0.48, 1.38)
                xc[40:42] = np.clip(xc[40:42], 2.0 * np.pi * 0.45, 2.0 * np.pi * 1.75)
            I_KH = I_D - K @ H_obs
            P = I_KH @ P_pred @ I_KH.T + K @ R_mat @ K.T
            P = 0.5 * (P + P.T)
            x = xc

            a_ref, v_ref, acc_ref = atlas_pv_acc(x[0:2], x[40:42], x[44:46], x[2:4], x[42:44])
            v_ref = np.clip(v_ref, -v_lim, v_lim)
            acc_ref = np.clip(acc_ref, -a_lim, a_lim)

            if ti == 1:
                for j in range(6):
                    v_fd = (a_ref[j] - out[0, j]) / dt
                    v_des = float(np.clip(v_ref[j] + np.clip(v_fd - v_ref[j], -120.0, 120.0), -v_lim, v_lim))
                    # Ensure (p1, v1, 0) is strictly 3rd-order viable before emitting!
                    def ok1(vc):
                        pc = out[0, j] + vc * dt
                        return (p_lo[j] <= pc <= p_hi[j]) and (peak_hi(pc, vc, 0.0) <= p_hi[j]) and (peak_lo(pc, vc, 0.0) >= p_lo[j])
                    if not ok1(v_des):
                        lo, hi = (0.0, v_des) if v_des > 0.0 else (v_des, 0.0)
                        for _ in range(16):
                            mid = 0.5 * (lo + hi)
                            if ok1(mid):
                                if v_des > 0.0:
                                    lo = mid
                                else:
                                    hi = mid
                            else:
                                if v_des > 0.0:
                                    hi = mid
                                else:
                                    lo = mid
                        v_des = lo if v_des > 0.0 else hi
                    out[1, j] = out[0, j] + v_des * dt
                    v_prev[j] = v_des
                continue

            for j in range(6):
                p_pr, v_pr, a_pr = out[ti - 1, j], v_prev[j], acc_prev[j]
                lo_a = -a_lim if ti == 2 else max(-a_lim, a_pr - dA)
                hi_a =  a_lim if ti == 2 else min( a_lim, a_pr + dA)
                if ti == 2:
                    acc_exact = ((a_ref[j] - p_pr) / dt - v_pr) / dt
                    acc_des = float(np.clip(acc_ref[j] + np.clip(acc_exact - acc_ref[j], -1800.0, 1800.0), lo_a, hi_a))
                else:
                    s0 = np.array([p_pr, v_pr, a_pr])
                    ref = np.empty(3 * H_mpc)
                    ref[0::3] = a_ref[j] + v_ref[j] * ks + 0.5 * acc_ref[j] * (ks ** 2)
                    ref[1::3] = v_ref[j] + acc_ref[j] * ks
                    ref[2::3] = acc_ref[j]
                    err0 = ref - Phi_s @ s0
                    j_vec = K_mpc @ err0
                    a_seq = a_pr + np.cumsum(j_vec) * dt
                    if np.max(np.abs(j_vec)) > j_lim or np.max(np.abs(a_seq)) > a_lim:
                        rhs = Phi_u.T @ (W_diag * err0)
                        j_vec = np.clip(j_vec, -j_lim, j_lim)
                        step_pg = 1.0 / L_qp
                        for _ in range(15):
                            j_vec = np.clip(j_vec - step_pg * (H_qp @ j_vec - rhs), -j_lim, j_lim)
                            ac = a_pr
                            for k in range(H_mpc):
                                an = ac + j_vec[k] * dt
                                if an > a_lim:
                                    j_vec[k] = (a_lim - ac) / dt
                                    an = a_lim
                                elif an < -a_lim:
                                    j_vec[k] = (-a_lim - ac) / dt
                                    an = -a_lim
                                ac = an
                    acc_des = float(np.clip(a_pr + j_vec[0] * dt, lo_a, hi_a))

                ok, sgn = is_viable(p_pr, v_pr, acc_des, j)
                if ok:
                    acc_c = acc_des
                elif sgn > 0:
                    a_l, a_h = lo_a, acc_des
                    if not is_viable(p_pr, v_pr, a_l, j)[0]:
                        acc_c = a_l
                    else:
                        for _ in range(14):
                            mid = 0.5 * (a_l + a_h)
                            if is_viable(p_pr, v_pr, mid, j)[0]:
                                a_l = mid
                            else:
                                a_h = mid
                        acc_c = a_l
                else:
                    a_l, a_h = acc_des, hi_a
                    if not is_viable(p_pr, v_pr, a_h, j)[0]:
                        acc_c = a_h
                    else:
                        for _ in range(14):
                            mid = 0.5 * (a_l + a_h)
                            if is_viable(p_pr, v_pr, mid, j)[0]:
                                a_h = mid
                            else:
                                a_l = mid
                        acc_c = a_h

                v_new = v_pr + acc_c * dt
                out[ti, j] = p_pr + v_new * dt
                v_prev[j] = v_new
                acc_prev[j] = acc_c

        return out
        # END EDIT
