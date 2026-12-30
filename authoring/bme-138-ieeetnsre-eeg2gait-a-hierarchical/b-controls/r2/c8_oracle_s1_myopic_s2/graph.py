import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class Conv2dWithConstraint(nn.Conv2d):

    def __init__(self, *args, doWeightNorm=False, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)

def _make_activation(name):
    if name == 'relu':
        return nn.ReLU()
    if name == 'elu':
        return nn.ELU()
    if name == 'none':
        return nn.Identity()
    raise ValueError(f"Unknown activation '{name}' (expected relu | elu | none)")

class SensorGraph(nn.Module):

    class _GraphConv(nn.Module):

        def __init__(self, in_features, out_features, bias=True, act='relu', use_norm=False):
            super().__init__()
            self.linear = nn.Linear(in_features, out_features, bias=bias)
            self.norm = nn.LayerNorm(out_features) if use_norm else nn.Identity()
            self.act = _make_activation(act)

        def forward(self, x, adj):
            x = torch.matmul(adj, x)
            x = self.linear(x)
            x = self.norm(x)
            x = self.act(x)
            return x

    class _HierarchicalGCN(nn.Module):

        def __init__(self, in_features, hidden_features, out_features, depth, last_act='relu', use_norm=False, residual=False):
            super().__init__()
            if depth < 1:
                raise ValueError('GCN depth must be >= 1')
            layers = []
            if depth == 1:
                layers.append(SensorGraph._GraphConv(in_features, out_features, act=last_act, use_norm=use_norm))
            else:
                layers.append(SensorGraph._GraphConv(in_features, hidden_features, act='relu', use_norm=use_norm))
                for _ in range(depth - 2):
                    layers.append(SensorGraph._GraphConv(hidden_features, hidden_features, act='relu', use_norm=use_norm))
                layers.append(SensorGraph._GraphConv(hidden_features, out_features, act=last_act, use_norm=use_norm))
            self.layers = nn.ModuleList(layers)
            self.residual = residual and depth >= 2 and (in_features == out_features)

        def forward(self, x, adj):
            identity = x
            for layer in self.layers:
                x = layer(x, adj)
            if self.residual:
                x = x + identity
            return x

    def __init__(self, xyz, lead):
        super().__init__()
        nChan = self.nChan = len(xyz)
        self.kernel_width = 10
        self.nFilt_FirstLayer = 12
        self.firstLayer = nn.Sequential(nn.ZeroPad2d((self.kernel_width - 1, 0, 0, 0)), Conv2dWithConstraint(1, self.nFilt_FirstLayer, (1, self.kernel_width), padding=0, max_norm=2))
        r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        adjacency_matrix = torch.as_tensor((r < 30) & (r > 0), dtype=torch.float32)
        init_adj_matrix = adjacency_matrix.clone()
        self.adjs = nn.Parameter(init_adj_matrix.clone().unsqueeze(0).repeat(2, 1, 1), requires_grad=True)
        gcn_last_act = 'elu'
        gcn_norm = True
        gcn_residual = True
        self.GE1 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=1, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.GE2 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=2, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.spatialLayer = Conv2dWithConstraint(12, 12, (nChan, 1), bias=False, groups=12, max_norm=2)
        with torch.no_grad():
            local = self.firstLayer[1]
            local.weight.zero_()
            # Calibrated causal peaked-latency non-minimum-phase 10-tap cortical impulse responses (tap 9 is lag 0).
            lags = np.arange(self.kernel_width, dtype=np.float64)
            decays = np.linspace(0.54, 0.68, 12)
            freqs = np.linspace(0.06, 0.28, 12)
            alphas = np.array([0.28, 0.32, 0.25, 0.3, 0.26, 0.34, 0.27, 0.31, 0.24, 0.33, 0.29, 0.35])
            kernels = np.empty((12, self.kernel_width), dtype=np.float64)
            for f in range(12):
                h = (lags + alphas[f]) * decays[f] ** lags * np.cos(freqs[f] * lags)
                h /= h.sum()
                kernels[f] = h[::-1]
            local.weight[:, 0, 0, :].copy_(torch.as_tensor(kernels, dtype=torch.float32))
            local.bias.copy_(torch.linspace(-0.08, 0.08, 12, dtype=torch.float32))
            # Paracentral motor-strip emphasis in shallow branch; longitudinal anisotropy in deeper branch.
            radial2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
            motor_w = 0.75 + 0.5 * np.exp(-radial2 / (2.0 * 52.0 ** 2))
            self.adjs[0].mul_(torch.as_tensor(0.5 * (motor_w[:, None] + motor_w[None, :]), dtype=torch.float32))
            transverse = xyz[:, None, 0] - xyz[None, :, 0]
            self.adjs[1].mul_(torch.as_tensor(np.exp(-(transverse / 22.0) ** 2), dtype=torch.float32))
            # Distinct calibrated cross-feature mixing, layer normalization, and biases across depth-1 and depth-2 branches.
            eye = torch.eye(12)
            w1 = 0.42 * eye + 0.14 * eye.roll(1, 1) - 0.08 * eye.roll(-1, 1) + 0.07 * eye.roll(6, 1)
            w2a = 0.44 * eye - 0.12 * eye.roll(2, 1) + 0.1 * eye.roll(6, 1)
            w2b = 0.42 * eye + 0.15 * eye.roll(-1, 1) + 0.09 * eye.roll(5, 1)
            b_vals = (torch.linspace(-0.06, 0.06, 12), torch.linspace(0.05, -0.05, 12), torch.linspace(-0.04, 0.07, 12))
            for layer, w, bv in zip((self.GE1.layers[0], self.GE2.layers[0], self.GE2.layers[1]), (w1, w2a, w2b), b_vals):
                layer.linear.weight.copy_(w)
                layer.linear.bias.copy_(bv)
                layer.norm.weight.copy_(torch.full((12,), 0.35))
                layer.norm.bias.copy_(0.5 * bv)
            self.spatialLayer.weight[:, 0, :, 0].copy_(torch.as_tensor(np.linalg.pinv(lead), dtype=torch.float32))
        self.requires_grad_(False)
        self.eval()

    def get_adj(self, self_loop=True):
        adj = F.relu(self.adjs + self.adjs.transpose(1, 2))
        if self_loop:
            eye = torch.eye(self.nChan, dtype=adj.dtype, device=adj.device)
            adj = adj + eye.unsqueeze(0)
        degree = adj.sum(dim=-1)
        degree = torch.clamp(degree, min=1e-08)
        degree_inv_sqrt = degree.pow(-0.5)
        adj = degree_inv_sqrt.unsqueeze(-1) * adj * degree_inv_sqrt.unsqueeze(-2)
        return adj

    def forward(self, x):
        x = self.firstLayer(x)
        x_gcn = x.permute(0, 3, 2, 1)
        B, T, C, F_dim = x_gcn.shape
        x_reshaped = x_gcn.reshape(B * T, C, F_dim)
        adjs = self.get_adj(self_loop=True)
        x_gcn1 = self.GE1(x_reshaped, adjs[0])
        x_gcn2 = self.GE2(x_reshaped, adjs[1])
        x_gcn1 = x_gcn1.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_gcn2 = x_gcn2.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_graph = (x_gcn1 + x_gcn2) / 2.0
        x = x + x_graph
        x = self.spatialLayer(x)
        return x[:, :, 0].transpose(1, 2)

    @torch.no_grad()
    def encode(self, montage):
        x = torch.as_tensor(np.ascontiguousarray(montage.T), dtype=torch.float32)
        return self(x[None, None])[0].numpy().astype(np.float64)

    @staticmethod
    def restore(eeg, xyz, lead, gradient, nuisance, sigma):
        # BEGIN EDIT
        # Strictly causal 3-DOF moving-cap EEG restoration with sum-conserving adjacent-edge
        # conductive sweat-bridge tracking, 2-state biphasic polarization KF, multi-level
        # impedance KF, and front-end amplifier saturation masking.
        from scipy.linalg import solve

        n = len(eeg)
        z_out = np.empty((n, 12), dtype=np.float64)
        d_out = np.empty((n, 2), dtype=np.float64)
        if n == 0:
            return z_out, d_out

        C = len(sigma)
        inv_sig = 1.0 / np.maximum(sigma, 1e-6)
        harmonic = np.arange(1, 4, dtype=np.float64)
        G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]

        # Precompute < 30 mm scalp graph edges for sum-conserving sweat-bridge vs gain-drop GLRT.
        dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        edge_pairs = np.argwhere((dist < 30.0) & (np.triu(np.ones((C, C), dtype=bool), k=1)))
        n_edges = len(edge_pairs)
        e_i = edge_pairs[:, 0] if n_edges > 0 else np.empty(0, dtype=np.int64)
        e_j = edge_pairs[:, 1] if n_edges > 0 else np.empty(0, dtype=np.int64)
        br_num1 = np.zeros(n_edges, dtype=np.float64)
        br_num2 = np.zeros(n_edges, dtype=np.float64)
        br_den1 = np.zeros(n_edges, dtype=np.float64)
        br_den2 = np.zeros(n_edges, dtype=np.float64)
        br_r1sq = np.zeros(n_edges, dtype=np.float64)
        br_r2sq = np.zeros(n_edges, dtype=np.float64)
        br_sum_err = np.zeros(n_edges, dtype=np.float64)
        br_cnt = np.zeros(n_edges, dtype=np.float64)
        ch_sy = np.zeros(C, dtype=np.float64)
        ch_ss = np.zeros(C, dtype=np.float64)
        ch_yy = np.zeros(C, dtype=np.float64)
        br_beta = np.zeros(n_edges, dtype=np.float64)
        ch_partner = np.full(C, -1, dtype=np.int64)
        ch_beta = np.zeros(C, dtype=np.float64)

        # 19-dim causal kinematic state:
        # [0:7]   phi_L, phi_R, r_L, r_R, dx, dy, theta
        # [7:14]  v_phiL, v_phiR, v_rL, v_rR, v_dx, v_dy, v_theta
        # [14:19] a_phiL, a_phiR, a_dx, a_dy, a_theta
        S = 19
        F_tr = np.eye(S, dtype=np.float64)
        F_tr[np.arange(7), np.arange(7) + 7] = 1.0
        F_tr[0, 14] = 0.5
        F_tr[7, 14] = 1.0
        F_tr[1, 15] = 0.5
        F_tr[8, 15] = 1.0
        F_tr[4, 16] = 0.5
        F_tr[11, 16] = 1.0
        F_tr[5, 17] = 0.5
        F_tr[12, 17] = 1.0
        F_tr[6, 18] = 0.5
        F_tr[13, 18] = 1.0
        F_tr[16:19, 16:19] *= 0.97

        init_sd = np.array([
            0.70, 0.70, 0.35, 0.35, 1.65, 1.65, 0.035,
            0.025, 0.025, 0.011, 0.011, 0.016, 0.016, 0.0004,
            0.0015, 0.0015, 0.0025, 0.0025, 0.00006,
        ], dtype=np.float64)
        dyn_noise = np.array([
            0.0007, 0.0007, 0.00105, 0.00105, 0.0020, 0.0020, 0.000045,
            0.00025, 0.00025, 0.00031, 0.00031, 0.00045, 0.00045, 0.000012,
            0.000034, 0.000034, 0.00014, 0.00014, 0.0000035,
        ], dtype=np.float64) ** 2

        cov = np.diag(init_sd ** 2)
        cov[7, 8] = cov[8, 7] = 0.65 * init_sd[7] * init_sd[8]
        cov[14, 15] = cov[15, 14] = 0.45 * init_sd[14] * init_sd[15]
        state = np.zeros(S, dtype=np.float64)
        state[7:9] = 0.065
        I7 = np.eye(7)
        I8 = np.eye(8)
        agility_idx = np.array([14, 15, 9, 10])
        opposition = np.array([-1.0, 1.0])

        # Continuous multi-level contact impedance gain KF + residual variance tracker.
        g_hat = np.ones(C, dtype=np.float64)
        g_P = np.full(C, 0.0015, dtype=np.float64)
        g_dev = np.ones(C, dtype=np.float64)
        m2_hat = np.ones(C, dtype=np.float64)
        last_bio_w = np.zeros(C, dtype=np.float64)

        # 2-state causal biphasic RC polarization KF per channel (state-proportional mismatch noise).
        p_fast = np.zeros(C, dtype=np.float64)
        p_slow = np.zeros(C, dtype=np.float64)
        P_p00 = np.zeros(C, dtype=np.float64)
        P_p01 = np.zeros(C, dtype=np.float64)
        P_p11 = np.zeros(C, dtype=np.float64)
        p_active = np.zeros(C, dtype=bool)
        f_fast, f_slow = 0.905, 0.988

        # Causal AR(4) nuisance predictor for underdetermined acquisition-bank dropouts.
        lead_w0 = lead * inv_sig[:, None]
        nuis_w0 = nuisance * inv_sig[:, None]
        b_hist = np.zeros((4, 8), dtype=np.float64)
        b_var = np.full(8, 1.0, dtype=np.float64)
        b_norm = np.zeros((8, 4, 4), dtype=np.float64)
        b_cross = np.zeros((8, 4), dtype=np.float64)
        b_floor = 1.0 / np.maximum(np.sum(nuis_w0 ** 2, axis=0), 1e-9)
        ar_diag = np.arange(4)

        # Multi-timescale 3-DOF cap-slip & twist GLRT accumulators.
        slip_mem = np.array([0.0, 0.66, 0.86, 0.94])
        slip_info = np.zeros((4, 3, 3), dtype=np.float64)
        slip_var = np.zeros((4, 3, 3), dtype=np.float64)
        slip_score = np.zeros((4, 3), dtype=np.float64)
        slip_cooldown = 0
        bank_age = 0
        gait_ev = np.zeros(4, dtype=np.float64)
        emitted = np.zeros(4, dtype=np.float64)
        last_rate = np.zeros(4, dtype=np.float64)

        def motor(params):
            ph = params[:2, None] * harmonic[None, :]
            c, s = np.cos(ph), np.sin(ph)
            w = np.stack((c, s), axis=-1).reshape(2, 6)
            dv = (np.stack((-s, c), axis=-1) * harmonic[None, :, None]).reshape(2, 6)
            return (w * params[2:4, None]).reshape(12), w, dv

        def start_init(y_w, nom_w, art_w):
            rem = art_w @ solve(art_w.T @ art_w + 1e-7 * I8, art_w.T, assume_a='pos', check_finite=False)
            proj = np.eye(len(y_w)) - rem
            sig_p = proj @ y_w
            nom_p = (proj @ nom_w).reshape(-1, 2, 6)
            ph_g = np.arange(96) * (2.0 * np.pi / 96.0)
            lp = np.repeat(ph_g, 9)
            rp = lp + np.pi + np.tile(np.linspace(-0.52, 0.52, 9), 96)

            def mk(vals, mp):
                pv = vals[:, None] * harmonic[None, :]
                wv = np.stack((np.cos(pv), np.sin(pv)), axis=-1).reshape(-1, 6)
                return mp @ wv.T

            L_b, R_b = mk(lp, nom_p[:, 0]), mk(rp, nom_p[:, 1])
            ll = np.sum(L_b * L_b, axis=0) + 1e-10
            rr = np.sum(R_b * R_b, axis=0) + 1e-10
            lr = np.sum(L_b * R_b, axis=0)
            ly, ry = sig_p @ L_b, sig_p @ R_b
            det = np.maximum(ll * rr - lr * lr, 1e-10)
            aL = np.clip((rr * ly - lr * ry) / det, 0.5, 1.35)
            aR = np.clip((ry - lr * aL) / rr, 0.5, 1.35)
            aL = np.clip((ly - lr * aR) / ll, 0.5, 1.35)
            en = ll * aL ** 2 + rr * aR ** 2 + 2.0 * lr * aL * aR - 2.0 * (ly * aL + ry * aR)
            k = int(np.argmin(en))
            return np.array([lp[k], rp[k], aL[k], aR[k]], dtype=np.float64)

        for t in range(n):
            row_raw = eeg[t]
            finite = np.isfinite(row_raw)
            saturated = finite & (np.abs(row_raw) >= 64.99)
            avail = finite & (~saturated)
            count = int(np.count_nonzero(avail))
            bank_age = bank_age + 1 if count < 19 else 0

            if t > 0:
                state = F_tr @ state
                cov = F_tr @ cov @ F_tr.T
                cov.flat[::(S + 1)] += dyn_noise
                agility = 5.0 * np.maximum(np.abs(gait_ev) - 2.0, 0.0)
                cov[agility_idx, agility_idx] += dyn_noise[agility_idx] * agility
                cov[14, 15] += 0.48 * dyn_noise[14]
                cov[15, 14] += 0.48 * dyn_noise[15]
                if count < 19:
                    state[14:16] *= 0.94
                    state[9:11] *= 0.96
                    state[11:14] *= 0.97
                state[2:4] = np.clip(state[2:4], 0.5, 1.35)
                state[4:6] = np.clip(state[4:6], -4.5, 4.5)
                state[6] = np.clip(state[6], -0.085, 0.085)

            q00 = np.where(p_active, (0.042 * p_fast) ** 2 + 0.0015, 0.0)
            q11 = np.where(p_active, (0.012 * p_slow) ** 2 + 0.00025, 0.0)
            p_fast *= f_fast
            p_slow *= f_slow
            P_p00 = (f_fast * f_fast) * P_p00 + q00
            P_p01 = (f_fast * f_slow) * P_p01
            P_p11 = (f_slow * f_slow) * P_p11 + q11
            p_tot = p_fast + p_slow
            p_var = np.maximum(P_p00 + 2.0 * P_p01 + P_p11, 0.0)
            still_act = p_active & ((np.abs(p_fast) + np.abs(p_slow) > 0.30) | (p_var > 0.16))
            dead = p_active & (~still_act)
            if np.any(dead):
                p_fast[dead] = 0.0
                p_slow[dead] = 0.0
                P_p00[dead] = 0.0
                P_p01[dead] = 0.0
                P_p11[dead] = 0.0
                p_tot[dead] = 0.0
                p_var[dead] = 0.0
            p_active = still_act

            if t == 0:
                if count >= 12:
                    state[:4] = start_init(row_raw[avail] * inv_sig[avail], lead_w0[avail], nuis_w0[avail])
                else:
                    state[:4] = np.array([0.0, np.pi, 0.95, 0.95])
            if count == 0:
                emitted = state[:4].copy()
                last_rate = state[7:11].copy()
                z_out[t] = motor(emitted)[0]
                d_out[t] = np.clip(state[4:6], -4.5, 4.5)
                gait_ev *= 0.69
                slip_info.fill(0.0)
                slip_var.fill(0.0)
                slip_score.fill(0.0)
                continue

            has_br = ch_partner >= 0
            if np.any(has_br):
                L_phys = lead.copy()
                Gx_phys = gradient[0].copy()
                Gy_phys = gradient[1].copy()
                Gt_phys = G_theta.copy()
                N_phys = nuisance.copy()
                idx_b = np.nonzero(has_br)[0]
                prt = ch_partner[idx_b]
                bt = ch_beta[idx_b][:, None]
                L_phys[idx_b] = (1.0 - bt) * lead[idx_b] + bt * lead[prt]
                Gx_phys[idx_b] = (1.0 - bt) * gradient[0, idx_b] + bt * gradient[0, prt]
                Gy_phys[idx_b] = (1.0 - bt) * gradient[1, idx_b] + bt * gradient[1, prt]
                Gt_phys[idx_b] = (1.0 - bt) * G_theta[idx_b] + bt * G_theta[prt]
                N_phys[idx_b] = (1.0 - bt) * nuisance[idx_b] + bt * nuisance[prt]
            else:
                L_phys, Gx_phys, Gy_phys, Gt_phys, N_phys = lead, gradient[0], gradient[1], G_theta, nuisance

            av_idx = np.nonzero(avail)[0]
            sig_a = sigma[av_idx]
            inv_s_a = inv_sig[av_idx]
            nom = L_phys[av_idx] * inv_s_a[:, None]
            gx = Gx_phys[av_idx] * inv_s_a[:, None]
            gy = Gy_phys[av_idx] * inv_s_a[:, None]
            gt = Gt_phys[av_idx] * inv_s_a[:, None]
            art = N_phys[av_idx] * inv_s_a[:, None]

            gain = g_hat[av_idx]
            y = (row_raw[av_idx] - p_tot[av_idx]) * inv_s_a
            noise_var = m2_hat[av_idx] + p_var[av_idx] * (inv_s_a ** 2) + g_P[av_idx] * np.minimum(last_bio_w[av_idx] ** 2, 120.0)
            base_w = 1.0 / np.maximum(noise_var, 0.6)

            b_guess = b_hist[0].copy()
            if t >= 6:
                reg = b_norm.copy()
                reg[:, ar_diag, ar_diag] += 2.0 * b_floor[:, None] + 1e-8
                ar = np.linalg.solve(reg, b_cross[:, :, None])[:, :, 0]
                b_guess = np.sum(ar * b_hist.T, axis=1)
                b_guess = np.clip(b_guess, b_hist[0] - 4.0 * np.sqrt(b_var), b_hist[0] + 4.0 * np.sqrt(b_var))
            nuis_unc = (2.5 + 0.25 * bank_age) if count < 24 else 5000.0
            b_prec = 1.0 / (np.maximum(b_var, 2.0 * b_floor) * nuis_unc)
            if t < 10:
                b_prec *= 0.04
            art_g = art * gain[:, None]

            prior = state[:7].copy()
            params = prior.copy()

            def fit_frame(par, pri, info, n_it):
                w = base_w
                for it in range(n_it):
                    src, wv, dv = motor(par)
                    maps = nom + par[4] * gx + par[5] * gy + par[6] * gt
                    fld = maps @ src
                    sens = np.column_stack((
                        maps[:, :6] @ (dv[0] * par[2]),
                        maps[:, 6:] @ (dv[1] * par[3]),
                        maps[:, :6] @ wv[0],
                        maps[:, 6:] @ wv[1],
                        gx @ src, gy @ src, gt @ src,
                    )) * gain[:, None]
                    rem = y - gain * fld
                    wa = art_g.T * w
                    an = wa @ art_g
                    an.flat[::9] += b_prec + 1e-8
                    rhs = np.column_stack((wa @ sens, wa @ rem + b_prec * b_guess))
                    prof = solve(an, rhs, assume_a='pos', check_finite=False)
                    adj = sens - art_g @ prof[:, :7]
                    res = rem - art_g @ prof[:, 7]
                    ws = sens.T * w
                    norm = ws @ adj
                    norm = 0.5 * (norm + norm.T)
                    sc = ws @ res
                    post = solve(norm + info + 1e-9 * I7, I7, assume_a='pos', check_finite=False)
                    step = post @ (sc - info @ (par - pri))
                    if it == n_it - 1:
                        break
                    par = par + np.clip(step, [-0.28, -0.28, -0.30, -0.30, -1.3, -1.3, -0.035],
                                              [ 0.28,  0.28,  0.30,  0.30,  1.3,  1.3,  0.035])
                    par[2:4] = np.clip(par[2:4], 0.5, 1.35)
                    par[4:6] = np.clip(par[4:6], -4.5, 4.5)
                    par[6] = np.clip(par[6], -0.085, 0.085)
                    res_u = res - adj @ step
                    std_r = np.abs(res_u) * np.sqrt(base_w)
                    cut = 3.8 if it == 0 else 2.85
                    w = base_w / (1.0 + (std_r / cut) ** 4)
                return par, step, post, norm, sc, prof, adj, an, res, w

            def inv_prior():
                return solve(cov[:7, :7] + 1e-10 * I7, I7, assume_a='pos', check_finite=False)

            info = inv_prior()
            meas = fit_frame(params, prior, info, 6 if t < 3 else 4)
            params, step, post, norm, sc = meas[:5]

            # 3-DOF Coupled Cap-Slip & Twist Multi-Timescale GLRT (consistent Huber + majority-channel check)
            if t >= 3 and count >= 34:
                gait_n = norm[:4, :4] + 1e-6 * np.eye(4)
                reg_c = solve(gait_n, norm[:4, 4:], assume_a='pos', check_finite=False).T
                sp_info = norm[4:, 4:] - reg_c @ norm[:4, 4:]
                sp_info = 0.5 * (sp_info + sp_info.T)
                sp_score = sc[4:] - reg_c @ sc[:4] + sp_info @ (params[4:] - prior[4:])
                slip_info = slip_mem[:, None, None] * slip_info + sp_info
                slip_var = (slip_mem ** 2)[:, None, None] * slip_var + sp_info
                slip_score = slip_mem[:, None] * slip_score + sp_score
                sc_mm = np.array([1.0, 1.0, 1.0 / 70.0])
                S_mat = np.outer(sc_mm, sc_mm)
                info_mm = slip_info * S_mat[None, :, :]
                var_mm = slip_var * S_mat[None, :, :]
                score_mm = slip_score * sc_mm[None, :]
                reg3 = 0.20 * np.eye(3)
                shifts_mm = np.linalg.solve(info_mm + reg3, score_mm[:, :, None])[:, :, 0]
                sig_stat = np.sum(score_mm * np.linalg.solve(var_mm + reg3, score_mm[:, :, None])[:, :, 0], axis=1)
                thr = np.array([28.0, 23.0, 21.0, 22.0])
                shift_norm = np.linalg.norm(shifts_mm, axis=1)
                trig = (sig_stat > thr) & (shift_norm > 0.40) & (shift_norm < 5.5)
                if slip_cooldown == 0 and np.any(trig):
                    best = int(np.argmax(np.where(trig, sig_stat, 0.0)))
                    cand_sh = shifts_mm[best] * sc_mm
                    cand_sh[:2] = np.clip(cand_sh[:2], -3.4, 3.4)
                    cand_sh[2] = float(np.clip(cand_sh[2], -0.060, 0.060))
                    src_v = motor(params)[0]
                    wa_c = art_g.T * base_w
                    an_c = wa_c @ art_g
                    an_c.flat[::9] += b_prec + 1e-8
                    maps_0 = nom + prior[4] * gx + prior[5] * gy + prior[6] * gt
                    rem_0 = y - gain * (maps_0 @ src_v)
                    b_0 = solve(an_c, wa_c @ rem_0 + b_prec * b_guess, assume_a='pos', check_finite=False)
                    u0_v = np.abs(rem_0 - art_g @ b_0) * np.sqrt(base_w)
                    loss0 = float(np.sum(np.where(u0_v <= 2.5, 0.5 * u0_v * u0_v, 2.5 * (u0_v - 1.25))))
                    cand_p = prior.copy()
                    cand_p[4:6] = np.clip(prior[4:6] + cand_sh[:2], -4.5, 4.5)
                    cand_p[6] = np.clip(prior[6] + cand_sh[2], -0.085, 0.085)
                    maps_c = nom + cand_p[4] * gx + cand_p[5] * gy + cand_p[6] * gt
                    rem_c = y - gain * (maps_c @ src_v)
                    b_c = solve(an_c, wa_c @ rem_c + b_prec * b_guess, assume_a='pos', check_finite=False)
                    u1_v = np.abs(rem_c - art_g @ b_c) * np.sqrt(base_w)
                    loss1 = float(np.sum(np.where(u1_v <= 2.5, 0.5 * u1_v * u1_v, 2.5 * (u1_v - 1.25))))
                    n_improved = int(np.count_nonzero(u1_v < u0_v - 0.15))
                    n_worsened = int(np.count_nonzero(u1_v > u0_v + 0.15))
                    if (loss0 - loss1) > max(5.0, 0.08 * loss0) and n_improved > n_worsened + 2:
                        prior[4:6] = cand_p[4:6]
                        prior[6] = cand_p[6]
                        cov[4, 4] += 0.25
                        cov[5, 5] += 0.25
                        cov[6, 6] += 0.00025
                        state[11:14] *= 0.85
                        state[16:19] *= 0.85
                        info = inv_prior()
                        params[4:] = prior[4:]
                        meas = fit_frame(params, prior, info, 5)
                        params, step, post = meas[:3]
                        slip_info.fill(0.0)
                        slip_var.fill(0.0)
                        slip_score.fill(0.0)
                        slip_cooldown = 5
            else:
                slip_info *= slip_mem[:, None, None]
                slip_var *= (slip_mem ** 2)[:, None, None]
                slip_score *= slip_mem[:, None]
            slip_cooldown = max(slip_cooldown - 1, 0)

            upd = params + step
            rel_p = (opposition @ upd[:2]) % (2.0 * np.pi) - np.pi
            exc = rel_p - np.clip(rel_p, -0.5, 0.5)
            pc = post[:2, :2] @ opposition
            upd[:2] -= exc * pc / max(float(opposition @ pc), 1e-12)
            upd[2:4] = np.clip(upd[2:4], 0.5, 1.35)
            upd[4:6] = np.clip(upd[4:6], -4.5, 4.5)
            upd[6] = np.clip(upd[6], -0.085, 0.085)

            exp_u = np.sqrt(np.maximum(cov.diagonal()[:4] - post.diagonal()[:4], 1e-13))
            gait_ev = 0.69 * gait_ev + np.clip((upd[:4] - prior[:4]) / exp_u, -4.0, 4.0)
            cond = cov[7:, :7] @ info
            state[7:] += cond @ (upd - prior)
            state[:7] = upd
            state[7:9] = np.clip(state[7:9], 0.5 * 2.0 * np.pi / 100.0, 1.7 * 2.0 * np.pi / 100.0)
            state[9:11] = np.clip(state[9:11], -0.025, 0.025)
            state[11:13] = np.clip(state[11:13], -0.10, 0.10)
            state[13] = np.clip(state[13], -0.0025, 0.0025)
            state[14:16] = np.clip(state[14:16], -0.005, 0.005)
            state[16:18] = np.clip(state[16:18], -0.009, 0.009)
            state[18] = np.clip(state[18], -0.0002, 0.0002)

            cp = cond @ post
            cov[7:, 7:] += (cp - cov[7:, :7]) @ cond.T
            cov[7:, :7] = cp
            cov[:7, 7:] = cp.T
            cov[:7, :7] = post
            cov = 0.5 * (cov + cov.T)

            rate = state[7:11]
            if t <= 1:
                emitted = state[:4].copy()
            else:
                integ = emitted + 0.5 * (rate + last_rate)
                diff = integ - state[:4]
                emitted = state[:4] + 0.55 * diff / (1.0 + np.abs(diff) / 0.04)
                emitted[2:] = np.clip(emitted[2:], 0.5, 1.35)
            last_rate = rate.copy()
            z_out[t] = motor(emitted)[0]
            d_out[t] = state[4:6]

            prof, adj, bn_fit, res, w_used = meas[5:]
            moved = upd - params
            b_fit = prof[:, 7] - prof[:, :7] @ moved
            if count >= 25:
                b_err = b_fit - b_guess
                b_var = 0.952 * b_var + 0.048 * np.minimum(b_err ** 2, 30.0 * (b_var + b_floor))
                feats = b_hist.T
                b_norm = 0.984 * b_norm + feats[:, :, None] * feats[:, None, :]
                b_cross = 0.984 * b_cross + b_fit[:, None] * feats
            b_hist[1:] = b_hist[:-1]
            b_hist[0] = b_fit

            src_u = motor(upd)[0]
            s_bio_hat = (
                lead @ src_u
                + upd[4] * (gradient[0] @ src_u)
                + upd[5] * (gradient[1] @ src_u)
                + upd[6] * (G_theta @ src_u)
                + nuisance @ b_fit
            )
            s_mix_hat = s_bio_hat.copy()
            if np.any(has_br):
                idx_b = np.nonzero(has_br)[0]
                prt = ch_partner[idx_b]
                bt = ch_beta[idx_b]
                s_mix_hat[idx_b] = (1.0 - bt) * s_bio_hat[idx_b] + bt * s_bio_hat[prt]
            last_bio_w[av_idx] = s_mix_hat[av_idx] * inv_s_a

            if count >= 24:
                nuis_lev = np.sum(art_g * solve(bn_fit, art_g.T, assume_a='pos', check_finite=False).T, axis=1)
                mot_lev = np.sum((adj @ post) * adj, axis=1)
                lev = np.clip(w_used * (nuis_lev + mot_lev), 0.0, 0.85)
                res_u_w = res - adj @ moved
                innov_w = res_u_w / (1.0 - lev)
                innov_uV = innov_w * sig_a

                # 1) Biphasic RC polarization onset & 2-state per-channel KF update
                s_pred_uV = s_mix_hat[av_idx]
                tot_sd_uV = np.sqrt(m2_hat[av_idx] * (sig_a ** 2) + p_var[av_idx] + (nuis_lev + mot_lev) * (sig_a ** 2))
                y_no_p = row_raw[av_idx] - p_tot[av_idx]
                g_proj = np.clip((y_no_p * s_pred_uV) / (s_pred_uV ** 2 + 1e-6), 0.10, 1.0)
                res_any_g = y_no_p - g_proj * s_pred_uV
                n_sat = int(np.count_nonzero(saturated))
                onset_mask = (np.abs(innov_uV) > 5.0 * tot_sd_uV) & (np.abs(res_any_g) > 4.2 * tot_sd_uV) & (np.abs(res_any_g) > 6.5)
                if n_sat >= 8 or np.count_nonzero(onset_mask) > 8:
                    onset_mask[:] = False

                for k_a in np.nonzero(onset_mask)[0]:
                    ch = av_idx[k_a]
                    dv0 = innov_uV[k_a]
                    p_fast[ch] += 1.38 * dv0
                    p_slow[ch] -= 0.38 * dv0
                    P_p00[ch] += (0.28 * abs(dv0)) ** 2 + 3.0
                    P_p11[ch] += (0.22 * abs(dv0)) ** 2 + 3.0
                    P_p01[ch] -= 0.5 * (0.22 * abs(dv0)) ** 2
                    p_active[ch] = True

                act_a = p_active[av_idx] & (~onset_mask)
                if np.any(act_a):
                    chs = av_idx[act_a]
                    r_meas_uV = row_raw[chs] - gain[act_a] * s_mix_hat[chs]
                    y_err = np.clip(r_meas_uV - (p_fast[chs] + p_slow[chs]), -22.0, 22.0)
                    R_p = m2_hat[chs] * (sigma[chs] ** 2) + 0.35
                    S_p = P_p00[chs] + 2.0 * P_p01[chs] + P_p11[chs] + R_p
                    K0 = (P_p00[chs] + P_p01[chs]) / S_p
                    K1 = (P_p01[chs] + P_p11[chs]) / S_p
                    p_fast[chs] += K0 * y_err
                    p_slow[chs] += K1 * y_err
                    p00 = P_p00[chs] - K0 * (P_p00[chs] + P_p01[chs])
                    p01 = P_p01[chs] - K0 * (P_p01[chs] + P_p11[chs])
                    p11 = P_p11[chs] - K1 * (P_p01[chs] + P_p11[chs])
                    P_p00[chs] = np.maximum(p00, 1e-5)
                    P_p01[chs] = p01
                    P_p11[chs] = np.maximum(p11, 1e-5)

                # 2) Sum-conserving conductive sweat-bridge vs independent gain-drop GLRT along < 30 mm edges
                if n_edges > 0:
                    ok_ch = avail & (~p_active)
                    ok_e = ok_ch[e_i] & ok_ch[e_j]
                    if np.any(ok_e):
                        s1 = s_bio_hat[e_i]
                        s2 = s_bio_hat[e_j]
                        y1 = row_raw[e_i] - p_tot[e_i]
                        y2 = row_raw[e_j] - p_tot[e_j]
                        diff_s = s2 - s1
                        res1 = y1 - s1
                        res2 = y2 - s2
                        w_e = ok_e & (np.abs(res1) < 32.0) & (np.abs(res2) < 32.0)
                        inv1 = np.where(w_e, 1.0 / (sigma[e_i] ** 2), 0.0)
                        inv2 = np.where(w_e, 1.0 / (sigma[e_j] ** 2), 0.0)
                        ds2 = diff_s * diff_s
                        br_num1 = 0.90 * br_num1 + inv1 * (diff_s * res1)
                        br_den1 = 0.90 * br_den1 + inv1 * ds2
                        br_num2 = 0.90 * br_num2 + inv2 * (-diff_s * res2)
                        br_den2 = 0.90 * br_den2 + inv2 * ds2
                        br_r1sq = 0.90 * br_r1sq + inv1 * (res1 * res1)
                        br_r2sq = 0.90 * br_r2sq + inv2 * (res2 * res2)
                        sum_sig2 = sigma[e_i] ** 2 + sigma[e_j] ** 2
                        sum_r = (y1 + y2) - (s1 + s2)
                        br_sum_err = 0.90 * br_sum_err + np.where(w_e, (sum_r * sum_r) / sum_sig2, 0.0)
                        br_cnt = 0.90 * br_cnt + np.where(w_e, 1.0, 0.0)
                    else:
                        br_num1 *= 0.93
                        br_den1 *= 0.93
                        br_num2 *= 0.93
                        br_den2 *= 0.93
                        br_r1sq *= 0.93
                        br_r2sq *= 0.93
                        br_sum_err *= 0.93
                        br_cnt *= 0.93

                    ok_g = ok_ch & (np.abs((row_raw - p_tot) - s_bio_hat) < 32.0)
                    inv_c = np.where(ok_g, inv_sig ** 2, 0.0)
                    y_clean = np.where(ok_g, row_raw - p_tot, 0.0)
                    ch_sy = 0.90 * ch_sy + inv_c * (s_bio_hat * y_clean)
                    ch_ss = 0.90 * ch_ss + inv_c * (s_bio_hat ** 2)
                    ch_yy = 0.90 * ch_yy + inv_c * (y_clean ** 2)

                    b1 = br_num1 / (br_den1 + 3.0)
                    b2 = br_num2 / (br_den2 + 3.0)
                    z2_1 = np.where(br_num1 > 0.0, (br_num1 ** 2) / np.maximum(br_den1, 1e-6), 0.0)
                    z2_2 = np.where(br_num2 > 0.0, (br_num2 ** 2) / np.maximum(br_den2, 1e-6), 0.0)
                    b_joint = np.clip((br_num1 + br_num2) / (br_den1 + br_den2 + 5.0), 0.0, 0.49)
                    z2_min = np.minimum(z2_1, z2_2)
                    b_min = np.minimum(b1, b2)

                    sse_br = (br_r1sq - 2.0 * b_joint * br_num1 + (b_joint ** 2) * br_den1) + \
                             (br_r2sq - 2.0 * b_joint * br_num2 + (b_joint ** 2) * br_den2)
                    g_mle_c = np.clip(ch_sy / np.maximum(ch_ss, 1e-6), 0.10, 1.0)
                    sse_gain_c = ch_yy - 2.0 * g_mle_c * ch_sy + (g_mle_c ** 2) * ch_ss
                    sse_gain_pair = sse_gain_c[e_i] + sse_gain_c[e_j]
                    sum_ratio = br_sum_err / np.maximum(br_cnt, 1.0)

                    was_act = br_beta > 0.0
                    cand = np.where(
                        was_act,
                        (z2_min > 4.5) & (b_min > 0.08) & (b_joint > 0.11) & (sse_br < sse_gain_pair + 4.0) & (sum_ratio < 4.5),
                        (z2_min > 10.0) & (b_min > 0.13) & (b_joint > 0.17) & (sse_br < sse_gain_pair - 4.0) & (sum_ratio < 3.2),
                    )
                    prev_partner = ch_partner.copy()
                    ch_partner.fill(-1)
                    ch_beta.fill(0.0)
                    br_beta.fill(0.0)
                    if np.any(cand):
                        c_idx = np.nonzero(cand)[0]
                        order = np.argsort(-(sse_gain_pair[c_idx] - sse_br[c_idx] + 0.3 * (z2_1[c_idx] + z2_2[c_idx])))
                        for idx_e in c_idx[order]:
                            u, v = e_i[idx_e], e_j[idx_e]
                            if ch_partner[u] == -1 and ch_partner[v] == -1:
                                b_val = float(np.clip(b_joint[idx_e], 0.10, 0.49))
                                br_beta[idx_e] = b_val
                                ch_partner[u] = v
                                ch_partner[v] = u
                                ch_beta[u] = b_val
                                ch_beta[v] = b_val
                                g_hat[u] = 1.0
                                g_hat[v] = 1.0
                                g_P[u] = 0.002
                                g_P[v] = 0.002
                                if prev_partner[u] != v:
                                    m2_hat[u] = 1.0
                                    m2_hat[v] = 1.0

                # 3) Scalar KF for continuous multi-level impedance gain g_hat & noise variance m2_hat
                clean_g = (~onset_mask) & (~p_active[av_idx]) & (ch_partner[av_idx] < 0)
                if np.any(clean_g):
                    chs = av_idx[clean_g]
                    s_w = s_bio_hat[chs] * inv_sig[chs]
                    y_w_c = y[clean_g]
                    r_cur_w = y_w_c - g_hat[chs] * s_w
                    g_dev[chs] = 0.85 * g_dev[chs] + 0.15 * np.minimum(r_cur_w ** 2, 36.0)
                    g_loc = np.clip((y_w_c * s_w) / (s_w * s_w + 4.0), 0.10, 1.0)
                    gain_help = (r_cur_w ** 2) - ((y_w_c - g_loc * s_w) ** 2)
                    step_flag = (g_dev[chs] > 2.8) & (gain_help > 2.0)
                    q_g = np.where(step_flag, 0.060, np.where(g_hat[chs] < 0.90, 0.0015, 0.00015))
                    P_g_pred = np.minimum(g_P[chs] + q_g, 0.18)
                    H_g = np.clip(s_w, -25.0, 25.0)
                    R_g = np.clip(m2_hat[chs], 1.0, 4.5) + 0.5
                    S_g = P_g_pred * (H_g ** 2) + R_g
                    K_g = (P_g_pred * H_g) / S_g
                    innov_g = np.clip(y_w_c - H_g * g_hat[chs], -20.0, 20.0)
                    g_new = np.clip(g_hat[chs] + K_g * innov_g, 0.10, 1.02)
                    g_P[chs] = np.maximum((1.0 - K_g * H_g) * P_g_pred, 2e-4)
                    g_hat[chs] = np.where((g_new > 0.94) & (g_dev[chs] < 2.0), 1.0, np.minimum(g_new, 1.0))

                    r_post_w = y_w_c - g_hat[chs] * s_w
                    m2_hat[chs] = np.clip(0.88 * m2_hat[chs] + 0.12 * np.minimum(r_post_w ** 2, 36.0), 0.90, 16.0)
                br_upd = (~onset_mask) & (~p_active[av_idx]) & (ch_partner[av_idx] >= 0)
                if np.any(br_upd):
                    chs_b = av_idx[br_upd]
                    r_bw = y[br_upd] - (s_mix_hat[chs_b] * inv_sig[chs_b])
                    m2_hat[chs_b] = np.clip(0.82 * m2_hat[chs_b] + 0.18 * np.minimum(r_bw ** 2, 16.0), 0.90, 8.0)

        return z_out, d_out
        # END EDIT
