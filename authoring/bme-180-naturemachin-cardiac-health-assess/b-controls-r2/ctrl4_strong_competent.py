import torch
from torch import nn


class ChannelWiseLinear(nn.Module):
    def __init__(self, num_channels, in_features, out_features):
        super(ChannelWiseLinear, self).__init__()
        self.num_channels = num_channels
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))
        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x, channel_indices):
        # x: [total_patches, in_features]
        # channel_indices: [total_patches]
        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]
        bias = self.bias[channel_indices]      # [total_patches, out_features]
        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return x


class DenseHead(ChannelWiseLinear):
    def __init__(self):
        super().__init__(13, 48, 25)

    def forward(self, tokens, ids, lost, calibration):
        b, c, n, _ = tokens.shape
        keys = ids[None, :, None].expand(b, c, n).reshape(-1)
        wearable = super().forward(tokens.flatten(0, 2), keys).view(b, c, n * 25)
        # Control 4: Strong Competent Classical Baseline.
        # Full bug-free causal pipeline:
        # - Unscrambles arbitrary ids ordering into canonical ascending (e0, e1) + PPG
        # - Tracks (p_n, e_n, h_n, D_n, S_n, Q_n, P_n, G_n, theta_n, A_n) via coordinate
        #   descent with robust Huber loss + AR(1) temporal prior + placement jump reset
        # - Estimates (a, d, w) per beat via ridge regression on unmixed ECG residual
        #   (WITHOUT joint ECG+PPG episode HMM, contact-offset C*L(j,l,l+q) disentanglement,
        #    or online vascular parameter (tau, c1, c2, c3) identification)
        # - Enforces exact Einthoven/Goldberger limb identities & [-4, 4] mV bounds.
        import math
        import numpy as np

        cal = calibration.detach().cpu().numpy().astype(np.float64, copy=False)
        if np.max(np.abs(cal)) == 0.0:
            return torch.zeros((1, 12, 200), dtype=torch.float64)

        w = wearable[0].detach().cpu().numpy().astype(np.float64, copy=False)
        lost_np = lost[0].detach().cpu().numpy().astype(np.bool_, copy=False)
        ids_list = [int(x) for x in ids.detach().cpu().tolist()]

        if not hasattr(self, "_st"):
            ecg_slots = sorted([(ids_list[i], i) for i in range(3) if ids_list[i] < 12])
            ppg_slot = [i for i in range(3) if ids_list[i] == 12][0]
            U = cal[0, 4, :12, 70].copy()
            V = cal[0, 4, :12, 144].copy()
            W = cal[0, 4, :12, 76].copy()
            U /= max(math.sqrt(float(np.mean(U * U))), 1e-12)
            V /= max(math.sqrt(float(np.mean(V * V))), 1e-12)
            W /= max(math.sqrt(float(np.mean(W * W))), 1e-12)
            self._st = {
                "e0": ecg_slots[0][0], "s0": ecg_slots[0][1],
                "e1": ecg_slots[1][0], "s1": ecg_slots[1][1],
                "sp": ppg_slot,
                "U": U, "V": V, "W": W,
                "beat": 0,
                "p": 0, "e": 0.0, "h": 0.0,
                "D": 0.0, "S": 0.0, "Q": 0.0, "P": 0.0,
                "G": 1.0, "theta": 0.0,
                "a": 0.0, "d": 0.0, "w": 0.0,
            }
        st = self._st
        e0, s0, e1, s1, sp = st["e0"], st["s0"], st["e1"], st["s1"], st["sp"]
        U, V, W = st["U"], st["V"], st["W"]
        j_arr = np.arange(200, dtype=np.float64)
        v_knots = np.array([0.0, 36.0, 50.0, 90.0, 126.0, 199.0], dtype=np.float64)

        def catmull_rom(arr, v):
            vc = np.clip(v, 0.0, 199.0)
            i = np.floor(vc).astype(np.int64)
            f = vc - i
            im1 = np.clip(i - 1, 0, 199)
            i0 = np.clip(i, 0, 199)
            ip1 = np.clip(i + 1, 0, 199)
            ip2 = np.clip(i + 2, 0, 199)
            a0 = arr[..., im1]
            b0 = arr[..., i0]
            c0 = arr[..., ip1]
            d0 = arr[..., ip2]
            return b0 + 0.5 * f * ((c0 - a0) + f * ((2.0 * a0 - 5.0 * b0 + 4.0 * c0 - d0) + f * (3.0 * (b0 - c0) + d0 - a0)))

        def eval_ecg_pair(p_idx, e_val, h_val, D_val, S_val, Q_val):
            u = j_arr - D_val
            u_k = np.array([0.0, 36.0, 50.0 - 20.0 * S_val, 90.0 + 20.0 * S_val, 126.0 + Q_val, 199.0 + Q_val])
            v = np.interp(u, u_k, v_knots)
            bb = np.clip((v - 90.0) / 12.0, 0.0, 1.0)
            z_s = (1.0 - bb) * e_val + bb * h_val
            zf = np.clip((z_s + 1.0) * 4.0, 0.0, 8.0)
            k0 = np.minimum(np.floor(zf).astype(np.int64), 7)
            al = zf - k0
            sub = cal[p_idx][:, [e0, e1], :]
            vals = catmull_rom(sub, v)  # [9, 2, 200]
            jj = np.arange(200)
            v0 = vals[k0, :, jj].T
            v1 = vals[k0 + 1, :, jj].T
            return (1.0 - al) * v0 + al * v1, v

        def eval_ecg_full(p_idx, e_val, h_val, D_val, S_val, Q_val):
            u = j_arr - D_val
            u_k = np.array([0.0, 36.0, 50.0 - 20.0 * S_val, 90.0 + 20.0 * S_val, 126.0 + Q_val, 199.0 + Q_val])
            v = np.interp(u, u_k, v_knots)
            bb = np.clip((v - 90.0) / 12.0, 0.0, 1.0)
            z_s = (1.0 - bb) * e_val + bb * h_val
            zf = np.clip((z_s + 1.0) * 4.0, 0.0, 8.0)
            k0 = np.minimum(np.floor(zf).astype(np.int64), 7)
            al = zf - k0
            vals = catmull_rom(cal[p_idx, :, :12, :], v)
            jj = np.arange(200)
            v0 = vals[k0, :, jj].T
            v1 = vals[k0 + 1, :, jj].T
            return (1.0 - al) * v0 + al * v1, v

        def eval_ppg(p_idx, e_val, dp_shift):
            zf = float(np.clip((e_val + 1.0) * 4.0, 0.0, 8.0))
            k0 = min(int(math.floor(zf)), 7)
            al = zf - k0
            row = (1.0 - al) * cal[p_idx, k0, 12] + al * cal[p_idx, k0 + 1, 12]
            return catmull_rom(row, j_arr - dp_shift)

        def huber(r, delta=0.08):
            ar = np.abs(r)
            return np.where(ar <= delta, 0.5 * ar * ar, delta * (ar - 0.5 * delta))

        # Patch-level retained masks
        m0 = np.repeat(~lost_np[s0], 25)
        m1 = np.repeat(~lost_np[s1], 25)
        mp = np.repeat(~lost_np[sp], 25)
        outage = (not m0.any()) and (not m1.any())

        # Remove slow linear baseline wander estimate from retained samples
        y_obs0 = w[s0].copy()
        y_obs1 = w[s1].copy()
        y_obsp = w[sp].copy()

        def detrend(sig, mask):
            if mask.sum() < 15:
                return sig
            # Remove robust median offset estimated from low-slope edges
            edge = mask & ((j_arr < 45) | (j_arr > 175))
            if edge.sum() >= 10:
                x = j_arr[edge]
                y = sig[edge]
                c = np.polyfit(x, y, 1)
                return sig - (c[0] * j_arr + c[1])
            return sig - np.median(sig[mask])

        y_obs0 = detrend(y_obs0, m0)
        y_obs1 = detrend(y_obs1, m1)
        y_obsp = detrend(y_obsp, mp)

        # AR(1) prior
        if st["beat"] == 0:
            D_pr, S_pr, Q_pr, P_pr = 0.0, 0.0, 0.0, 0.0
            e_pr = 0.0
        else:
            D_pr = 0.95 * st["D"]
            S_pr = 0.95 * st["S"]
            Q_pr = 0.95 * st["Q"]
            P_pr = 0.95 * st["P"]
            e_pr = st["e"]

        if outage:
            # Update (D, e) mildly from PPG patches 3..6 while holding pattern p fixed
            p_cur = st["p"]
            best_loss = float("inf")
            best_de = (D_pr, e_pr)
            G_cur = st["G"]
            for d_off in np.linspace(-2.5, 2.5, 11):
                D_c = float(np.clip(D_pr + d_off, -10.0, 10.0))
                for e_off in np.linspace(-0.4, 0.4, 5):
                    e_c = float(np.clip(e_pr + e_off, -1.0, 1.0))
                    ppg_hat = G_cur * eval_ppg(p_cur, e_c, D_c + P_pr)
                    r = (y_obsp - ppg_hat)[mp]
                    loss = float(np.mean(huber(r, 0.06))) + 0.0005 * (d_off ** 2) + 0.002 * (e_off ** 2)
                    if loss < best_loss:
                        best_loss = loss
                        best_de = (D_c, e_c)
            D_hat, e_hat = best_de
            S_hat, Q_hat, P_hat = S_pr, Q_pr, P_pr
            h_hat = e_hat if st["beat"] == 0 else (0.8 * st["h"] + 0.2 * e_hat)
            A_hat = 1.0
            a_hat = 0.7 * st["a"]
            d_hat = 0.7 * st["d"]
            w_hat = 0.95 * st["w"]
            B_full, v = eval_ecg_full(p_cur, e_hat, h_hat, D_hat, S_hat, Q_hat)
        else:
            # Reception beat: joint search over (p, D, theta, G) then refine (e, S, Q, A)
            both = m0 & m1
            # Coarse search for (p, D, theta, G)
            if st["beat"] == 0:
                D_grid = np.linspace(-8.0, 8.0, 17)
                th_grid = np.linspace(-0.84, 0.84, 15)
            else:
                D_grid = np.clip(D_pr + np.linspace(-3.0, 3.0, 13), -10.0, 10.0)
                th_grid = np.unique(np.concatenate([
                    np.clip(st["theta"] + np.linspace(-0.15, 0.15, 5), -0.88, 0.88),
                    np.linspace(-0.84, 0.84, 11),
                ]))

            p_cands = [0, 1] if st["beat"] == 0 else [st["p"], 1 - st["p"]]
            best_score = float("inf")
            best_cfg = (st["p"], D_pr, st["theta"], st["G"])

            # Use QRS + T window mask for coarse alignment
            q_mask0 = m0 & (j_arr >= 30) & (j_arr < 180)
            q_mask1 = m1 & (j_arr >= 30) & (j_arr < 180)

            for p_c in p_cands:
                p_pen = 0.0 if (st["beat"] == 0 or p_c == st["p"]) else 0.0008
                for D_c in D_grid:
                    h_c = e_pr if st["beat"] == 0 else (0.8 * st["h"] + 0.2 * e_pr)
                    B2, _ = eval_ecg_pair(p_c, e_pr, h_c, float(D_c), S_pr, Q_pr)
                    b0, b1 = B2[0], B2[1]
                    for th_c in th_grid:
                        ct, sn = math.cos(float(th_c)), math.sin(float(th_c))
                        r0 = ct * b0 - sn * b1
                        r1 = sn * b0 + ct * b1
                        # Closed-form gain on retained samples
                        num = 0.0
                        den = 1e-8
                        if q_mask0.any():
                            num += float(np.dot(r0[q_mask0], y_obs0[q_mask0]))
                            den += float(np.dot(r0[q_mask0], r0[q_mask0]))
                        if q_mask1.any():
                            num += float(np.dot(r1[q_mask1], y_obs1[q_mask1]))
                            den += float(np.dot(r1[q_mask1], r1[q_mask1]))
                        g_c = float(np.clip(num / den, 0.74, 1.26))
                        err = 0.0
                        cnt = 0
                        if q_mask0.any():
                            err += float(np.sum(huber(y_obs0[q_mask0] - g_c * r0[q_mask0], 0.08)))
                            cnt += int(q_mask0.sum())
                        if q_mask1.any():
                            err += float(np.sum(huber(y_obs1[q_mask1] - g_c * r1[q_mask1], 0.08)))
                            cnt += int(q_mask1.sum())
                        sc = err / max(cnt, 1) + p_pen
                        if st["beat"] > 0:
                            sc += 0.00015 * ((D_c - D_pr) ** 2)
                            if abs(th_c - st["theta"]) > 0.12:
                                sc += 0.0004
                        if sc < best_score:
                            best_score = sc
                            best_cfg = (p_c, float(D_c), float(th_c), g_c)

            p_cur, D_hat, th_hat, G_raw = best_cfg
            # Coordinate refinement of (D, e, S, Q, theta)
            e_hat = e_pr
            S_hat = S_pr
            Q_hat = Q_pr

            def eval_loss(D_v, e_v, S_v, Q_v, th_v):
                h_v = e_v if st["beat"] == 0 else (0.8 * st["h"] + 0.2 * e_v)
                B2, _ = eval_ecg_pair(p_cur, e_v, h_v, D_v, S_v, Q_v)
                ct, sn = math.cos(th_v), math.sin(th_v)
                r0 = ct * B2[0] - sn * B2[1]
                r1 = sn * B2[0] + ct * B2[1]
                num = 0.0
                den = 1e-8
                if q_mask0.any():
                    num += float(np.dot(r0[q_mask0], y_obs0[q_mask0]))
                    den += float(np.dot(r0[q_mask0], r0[q_mask0]))
                if q_mask1.any():
                    num += float(np.dot(r1[q_mask1], y_obs1[q_mask1]))
                    den += float(np.dot(r1[q_mask1], r1[q_mask1]))
                g_v = float(np.clip(num / den, 0.74, 1.26))
                err = 0.0
                cnt = 0
                if q_mask0.any():
                    err += float(np.sum(huber(y_obs0[q_mask0] - g_v * r0[q_mask0], 0.06)))
                    cnt += int(q_mask0.sum())
                if q_mask1.any():
                    err += float(np.sum(huber(y_obs1[q_mask1] - g_v * r1[q_mask1], 0.06)))
                    cnt += int(q_mask1.sum())
                return err / max(cnt, 1), g_v

            cur_l, G_raw = eval_loss(D_hat, e_hat, S_hat, Q_hat, th_hat)
            for step_D in (0.5, 0.2):
                for d_off in (-step_D, step_D):
                    Dc = float(np.clip(D_hat + d_off, -10.0, 10.0))
                    lv, gv = eval_loss(Dc, e_hat, S_hat, Q_hat, th_hat)
                    if lv < cur_l:
                        cur_l, D_hat, G_raw = lv, Dc, gv
            for e_c in np.clip(e_hat + np.linspace(-0.6, 0.6, 7), -1.0, 1.0):
                lv, gv = eval_loss(D_hat, float(e_c), S_hat, Q_hat, th_hat)
                if lv < cur_l:
                    cur_l, e_hat, G_raw = lv, float(e_c), gv
            for S_c in np.clip(S_hat + np.linspace(-0.10, 0.10, 5), -0.22, 0.22):
                lv, gv = eval_loss(D_hat, e_hat, float(S_c), Q_hat, th_hat)
                if lv < cur_l:
                    cur_l, S_hat, G_raw = lv, float(S_c), gv
            for Q_c in np.clip(Q_hat + np.linspace(-4.0, 4.0, 5), -11.0, 11.0):
                lv, gv = eval_loss(D_hat, e_hat, S_hat, float(Q_c), th_hat)
                if lv < cur_l:
                    cur_l, Q_hat, G_raw = lv, float(Q_c), gv
            for th_c in np.clip(th_hat + np.linspace(-0.08, 0.08, 5), -0.88, 0.88):
                lv, gv = eval_loss(D_hat, e_hat, S_hat, Q_hat, float(th_c))
                if lv < cur_l:
                    cur_l, th_hat, G_raw = lv, float(th_c), gv

            # EWMA placement gain/angle smoothing with jump detection
            if st["beat"] == 0 or abs(th_hat - st["theta"]) > 0.12 or abs(G_raw - st["G"]) > 0.10:
                G_hat = G_raw
                th_sm = th_hat
            else:
                G_hat = 0.75 * st["G"] + 0.25 * G_raw
                th_sm = 0.75 * st["theta"] + 0.25 * th_hat
            A_hat = float(np.clip(G_raw / max(G_hat, 1e-4), 0.96, 1.04))

            # Update P from PPG
            best_pl = float("inf")
            P_hat = P_pr
            for p_off in np.linspace(-2.5, 2.5, 9):
                Pc = float(np.clip(P_pr + p_off, -5.0, 5.0))
                ph = G_hat * eval_ppg(p_cur, e_hat, D_hat + Pc)
                pl = float(np.mean(huber((y_obsp - ph)[mp], 0.06))) + 0.0004 * (p_off ** 2)
                if pl < best_pl:
                    best_pl = pl
                    P_hat = Pc

            h_hat = e_hat if st["beat"] == 0 else (0.8 * st["h"] + 0.2 * e_hat)
            B_full, v = eval_ecg_full(p_cur, e_hat, h_hat, D_hat, S_hat, Q_hat)
            B_full = A_hat * B_full

            # Estimate (a, d, w) via simple ridge regression on ECG ST-T residual (no PPG episode HMM, no contact-offset model)
            J_env = 0.25 * (1.0 + np.tanh((v - 91.0) / 5.0)) * (1.0 - np.tanh((v - 128.0) / 8.0))
            K_env = np.exp(-0.5 * ((v - 146.0) / 14.0) ** 2)
            fa = J_env - 0.75 * K_env
            fd = J_env + 0.75 * K_env
            fw = J_env + 0.4 * K_env

            ct, sn = math.cos(th_sm), math.sin(th_sm)
            # Basis in rotated device frame for channels 0 and 1
            def rot_basis(vec12, f_env):
                b_e0 = vec12[e0] * f_env
                b_e1 = vec12[e1] * f_env
                return G_hat * (ct * b_e0 - sn * b_e1), G_hat * (sn * b_e0 + ct * b_e1)

            ba0, ba1 = rot_basis(U, fa)
            bd0, bd1 = rot_basis(V, fd)
            bw0, bw1 = rot_basis(W, fw)

            r_e0 = y_obs0 - G_hat * (ct * B_full[e0] - sn * B_full[e1])
            r_e1 = y_obs1 - G_hat * (sn * B_full[e0] + ct * B_full[e1])

            st_win = (j_arr >= 85) & (j_arr < 180)
            use0 = m0 & st_win
            use1 = m1 & st_win
            rows_X = []
            rows_y = []
            if use0.any():
                rows_X.append(np.stack([ba0[use0], bd0[use0], bw0[use0]], axis=1))
                rows_y.append(r_e0[use0])
            if use1.any():
                rows_X.append(np.stack([ba1[use1], bd1[use1], bw1[use1]], axis=1))
                rows_y.append(r_e1[use1])
            if rows_X:
                X_mat = np.concatenate(rows_X, axis=0)
                y_vec = np.concatenate(rows_y, axis=0)
                reg = np.diag([4.0, 4.0, 25.0])
                coef = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ y_vec)
                a_hat = float(np.clip(coef[0], -0.20, 0.20))
                d_hat = float(np.clip(coef[1], -0.20, 0.20))
                w_hat = float(np.clip(coef[2], -0.042, 0.042))
            else:
                a_hat, d_hat, w_hat = 0.7 * st["a"], 0.7 * st["d"], 0.95 * st["w"]

            st["G"] = G_hat
            st["theta"] = th_sm

        J_env = 0.25 * (1.0 + np.tanh((v - 91.0) / 5.0)) * (1.0 - np.tanh((v - 128.0) / 8.0))
        K_env = np.exp(-0.5 * ((v - 146.0) / 14.0) ** 2)
        Y_hat = (
            B_full
            + a_hat * U[:, None] * (J_env - 0.75 * K_env)[None, :]
            + d_hat * V[:, None] * (J_env + 0.75 * K_env)[None, :]
            + w_hat * W[:, None] * (J_env + 0.4 * K_env)[None, :]
        )
        Y_hat = np.clip(Y_hat, -4.0, 4.0)
        # Exact Einthoven & Goldberger limb identities
        lead_I = Y_hat[0]
        lead_II = Y_hat[1]
        Y_hat[2] = lead_II - lead_I
        Y_hat[3] = -0.5 * (lead_I + lead_II)
        Y_hat[4] = lead_I - 0.5 * lead_II
        Y_hat[5] = lead_II - 0.5 * lead_I
        Y_hat = np.clip(Y_hat, -4.0, 4.0)

        st["beat"] += 1
        st["p"] = p_cur
        st["e"] = e_hat
        st["h"] = h_hat
        st["D"] = D_hat
        st["S"] = S_hat
        st["Q"] = Q_hat
        st["P"] = P_hat
        st["a"] = a_hat
        st["d"] = d_hat
        st["w"] = w_hat

        return torch.from_numpy(Y_hat).unsqueeze(0)
