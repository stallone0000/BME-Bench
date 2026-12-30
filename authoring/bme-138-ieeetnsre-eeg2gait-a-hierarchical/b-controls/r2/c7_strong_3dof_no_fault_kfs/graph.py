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
        from scipy.linalg import solve

        n = len(eeg)
        z_out = np.zeros((n, 12), dtype=np.float64)
        d_out = np.zeros((n, 2), dtype=np.float64)
        if n == 0:
            return z_out, d_out

        C = len(sigma)
        inv_sig = 1.0 / np.maximum(sigma, 1e-6)
        harm = np.arange(1, 4, dtype=np.float64)
        G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]
        L_w = lead * inv_sig[:, None]
        Gx_w = gradient[0] * inv_sig[:, None]
        Gy_w = gradient[1] * inv_sig[:, None]
        Gt_w = G_theta * inv_sig[:, None]
        N_w = nuisance * inv_sig[:, None]

        # 14-dim causal 3-DOF EKF: [phi_L, phi_R, r_L, r_R, dx, dy, theta, v_...]
        S = 14
        F = np.eye(S, dtype=np.float64)
        F[np.arange(7), np.arange(7) + 7] = 1.0
        F[9:14, 9:14] *= 0.96

        Q = np.diag(np.array([
            0.0022, 0.0022, 0.0022, 0.0022, 0.014, 0.014, 0.00032,
            0.0007, 0.0007, 0.0008, 0.0008, 0.0038, 0.0038, 0.00008,
        ], dtype=np.float64) ** 2)

        state = np.array([0.0, np.pi, 0.95, 0.95, 0.0, 0.0, 0.0, 0.065, 0.065, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        P = np.diag(np.array([0.8, 0.8, 0.35, 0.35, 1.5, 1.5, 0.035, 0.025, 0.025, 0.015, 0.015, 0.03, 0.03, 0.0006]) ** 2)
        ch_var = np.ones(C, dtype=np.float64)
        b_ema = np.zeros(8, dtype=np.float64)
        I7 = np.eye(7)
        I8 = np.eye(8)

        def motor_basis(par):
            ph = par[:2, None] * harm[None, :]
            c, s = np.cos(ph), np.sin(ph)
            w = np.stack((c, s), axis=-1).reshape(2, 6)
            dv = (np.stack((-s, c), axis=-1) * harm[None, :, None]).reshape(2, 6)
            return (w * par[2:4, None]).reshape(12), w, dv

        for t in range(n):
            row = eeg[t]
            fin = np.isfinite(row)
            ok = fin & (np.abs(row) < 64.99)
            cnt = int(np.count_nonzero(ok))

            if t > 0:
                state = F @ state
                P = F @ P @ F.T + Q
                state[2:4] = np.clip(state[2:4], 0.5, 1.35)
                state[4:6] = np.clip(state[4:6], -4.5, 4.5)
                state[6] = np.clip(state[6], -0.085, 0.085)
                state[7:9] = np.clip(state[7:9], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)

            if t == 0 and cnt >= 16:
                Nw = N_w[ok]
                Lw = L_w[ok]
                yw = row[ok] * inv_sig[ok]
                proj = np.eye(cnt) - Nw @ solve(Nw.T @ Nw + 1e-6 * I8, Nw.T, assume_a="pos", check_finite=False)
                yp = proj @ yw
                Lp = (proj @ Lw).reshape(-1, 2, 6)
                grid = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
                best_e = 1e18
                best_p = state[:4].copy()
                for pl in grid:
                    for dp in (-0.3, 0.0, 0.3):
                        pr = pl + np.pi + dp
                        wl = np.array([np.cos(pl), np.sin(pl), np.cos(2*pl), np.sin(2*pl), np.cos(3*pl), np.sin(3*pl)])
                        wr = np.array([np.cos(pr), np.sin(pr), np.cos(2*pr), np.sin(2*pr), np.cos(3*pr), np.sin(3*pr)])
                        B2 = np.column_stack([Lp[:, 0] @ wl, Lp[:, 1] @ wr])
                        amp = np.clip(solve(B2.T @ B2 + 1e-6 * np.eye(2), B2.T @ yp, assume_a="pos", check_finite=False), 0.5, 1.35)
                        err = float(np.sum((yp - B2 @ amp) ** 2))
                        if err < best_e:
                            best_e = err
                            best_p = np.array([pl, pr, amp[0], amp[1]])
                state[:4] = best_p

            if cnt >= 10:
                idx = np.nonzero(ok)[0]
                yw = row[idx] * inv_sig[idx]
                Lw, Gx, Gy, Gt, Nw = L_w[idx], Gx_w[idx], Gy_w[idx], Gt_w[idx], N_w[idx]
                base_w = 1.0 / np.maximum(ch_var[idx], 0.8)

                prior = state[:7].copy()
                info = solve(P[:7, :7] + 1e-9 * I7, I7, assume_a="pos", check_finite=False)
                b_prec = (0.04 if cnt < 22 else 1e-4) * np.ones(8)
                par = prior.copy()
                w = base_w.copy()
                for it in range(4):
                    src, wv, dv = motor_basis(par)
                    M = Lw + par[4] * Gx + par[5] * Gy + par[6] * Gt
                    fld = M @ src
                    J = np.column_stack([
                        M[:, :6] @ (dv[0] * par[2]),
                        M[:, 6:] @ (dv[1] * par[3]),
                        M[:, :6] @ wv[0],
                        M[:, 6:] @ wv[1],
                        Gx @ src,
                        Gy @ src,
                        Gt @ src,
                    ])
                    rem = yw - fld
                    wN = Nw.T * w
                    An = wN @ Nw + np.diag(b_prec + 1e-7)
                    rhs = np.column_stack([wN @ J, wN @ rem + b_prec * b_ema])
                    prof = solve(An, rhs, assume_a="pos", check_finite=False)
                    Jp = J - Nw @ prof[:, :7]
                    rp = rem - Nw @ prof[:, 7]
                    H = J.T @ (Jp * w[:, None])
                    H = 0.5 * (H + H.T)
                    g_sc = J.T @ (rp * w)
                    post = solve(H + info + 1e-8 * I7, I7, assume_a="pos", check_finite=False)
                    step = post @ (g_sc - info @ (par - prior))
                    if it < 3:
                        par = par + np.clip(step, [-0.25, -0.25, -0.25, -0.25, -1.0, -1.0, -0.03],
                                                  [ 0.25,  0.25,  0.25,  0.25,  1.0,  1.0,  0.03])
                        par[2:4] = np.clip(par[2:4], 0.5, 1.35)
                        par[4:6] = np.clip(par[4:6], -4.5, 4.5)
                        par[6] = np.clip(par[6], -0.085, 0.085)
                        ru = np.abs(rp - Jp @ step) * np.sqrt(base_w)
                        w = base_w / (1.0 + (ru / 2.6) ** 2)

                upd = par + step
                upd[2:4] = np.clip(upd[2:4], 0.5, 1.35)
                upd[4:6] = np.clip(upd[4:6], -4.5, 4.5)
                upd[6] = np.clip(upd[6], -0.085, 0.085)
                rel = (upd[1] - upd[0]) % (2.0 * np.pi) - np.pi
                if abs(rel) > 0.5:
                    diff = rel - np.clip(rel, -0.5, 0.5)
                    upd[0] += 0.5 * diff
                    upd[1] -= 0.5 * diff

                K_gain = P[7:, :7] @ info
                state[7:] += K_gain @ (upd - prior)
                state[:7] = upd
                state[7:9] = np.clip(state[7:9], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
                state[9:11] = np.clip(state[9:11], -0.025, 0.025)
                state[11:13] = np.clip(state[11:13], -0.12, 0.12)
                state[13] = np.clip(state[13], -0.0025, 0.0025)
                cp = K_gain @ post
                P[7:, 7:] += (cp - P[7:, :7]) @ K_gain.T
                P[7:, :7] = cp
                P[:7, 7:] = cp.T
                P[:7, :7] = post
                P = 0.5 * (P + P.T)

                if cnt >= 24:
                    b_fit = prof[:, 7] - prof[:, :7] @ (upd - par)
                    b_ema = 0.85 * b_ema + 0.15 * b_fit
                    res_post = rp - Jp @ (upd - par)
                    ch_var[idx] = np.clip(0.90 * ch_var[idx] + 0.10 * np.minimum(res_post ** 2, 25.0), 0.9, 12.0)

            z_out[t] = np.clip(motor_basis(state[:4])[0], -1.6, 1.6)
            d_out[t] = np.clip(state[4:6], -4.5, 4.5)

        return z_out, d_out
        # END EDIT
