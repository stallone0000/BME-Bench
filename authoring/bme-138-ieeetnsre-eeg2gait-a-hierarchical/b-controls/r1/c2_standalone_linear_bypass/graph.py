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
        gcn_last_act = 'relu'
        gcn_norm = gcn_residual = False
        self.GE1 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=1, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.GE2 = self._HierarchicalGCN(in_features=self.nFilt_FirstLayer, hidden_features=self.nFilt_FirstLayer, out_features=self.nFilt_FirstLayer, depth=2, last_act=gcn_last_act, use_norm=gcn_norm, residual=gcn_residual)
        self.spatialLayer = Conv2dWithConstraint(12, 12, (nChan, 1), bias=False, groups=12, max_norm=2)
        with torch.no_grad():
            local = self.firstLayer[1]
            local.weight.zero_()
            # Calibrated causal minimum-phase 10-tap impulse responses (tap 9 is lag 0).
            lags = np.arange(self.kernel_width, dtype=np.float64)
            decays = np.linspace(0.56, 0.7, 12)
            freqs = np.linspace(0.08, 0.34, 12)
            kernels = np.empty((12, self.kernel_width), dtype=np.float64)
            for f in range(12):
                h = decays[f] ** lags * np.cos(freqs[f] * lags)
                h /= h.sum()
                kernels[f] = h[::-1]
            local.weight[:, 0, 0, :].copy_(torch.as_tensor(kernels, dtype=torch.float32))
            local.bias.zero_()
            # Paracentral motor-strip emphasis in shallow branch; longitudinal anisotropy in deeper branch.
            radial2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
            motor_w = 0.75 + 0.5 * np.exp(-radial2 / (2.0 * 52.0 ** 2))
            self.adjs[0].mul_(torch.as_tensor(0.5 * (motor_w[:, None] + motor_w[None, :]), dtype=torch.float32))
            transverse = xyz[:, None, 0] - xyz[None, :, 0]
            self.adjs[1].mul_(torch.as_tensor(np.exp(-(transverse / 22.0) ** 2), dtype=torch.float32))
            # Distinct calibrated feature mixing weights across depth-1 and depth-2 GCN branches.
            eye = torch.eye(12)
            w1 = 0.44 * eye + 0.13 * eye.roll(1, 1) - 0.07 * eye.roll(-1, 1) + 0.06 * eye.roll(6, 1)
            w2a = 0.46 * eye - 0.11 * eye.roll(2, 1) + 0.09 * eye.roll(6, 1)
            w2b = 0.44 * eye + 0.14 * eye.roll(-1, 1) + 0.08 * eye.roll(5, 1)
            for layer, w in ((self.GE1.layers[0], w1), (self.GE2.layers[0], w2a), (self.GE2.layers[1], w2b)):
                layer.linear.weight.copy_(w)
                layer.linear.bias.zero_()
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
        # Strong causal 8-D EKF on (phi_L, omega_L, r_L, phi_R, omega_R, r_R, dx, dy) with standard Huber weighting
        # (no abrupt-slip change-point covariance reset, no high-impedance gain estimation, no pop RC transient state)
        n = len(eeg)
        inv_sig2 = 1.0 / (sigma ** 2)
        def z_and_jac(pL, rL, pR, rR):
            z = np.empty(12); J = np.zeros((12, 4))
            for k in range(1, 4):
                cL, sL = np.cos(k * pL), np.sin(k * pL)
                cR, sR = np.cos(k * pR), np.sin(k * pR)
                iL = 2 * (k - 1); iR = 6 + iL
                z[iL] = rL * cL; z[iL + 1] = rL * sL
                z[iR] = rR * cR; z[iR + 1] = rR * sR
                J[iL, 0] = -k * rL * sL; J[iL + 1, 0] = k * rL * cL
                J[iL, 1] = cL;           J[iL + 1, 1] = sL
                J[iR, 2] = -k * rR * sR; J[iR + 1, 2] = k * rR * cR
                J[iR, 3] = cR;           J[iR + 1, 3] = sR
            return z, J
        obs0 = np.isfinite(eeg[0])
        A0 = np.hstack([lead[obs0], nuisance[obs0]])
        Aw0 = A0 * inv_sig2[obs0, None]
        z0 = np.linalg.lstsq(Aw0.T @ A0 + 1e-4 * np.eye(20), Aw0.T @ eeg[0, obs0], rcond=None)[0][:12]
        x = np.array([
            np.arctan2(z0[1], z0[0]), 2.0 * np.pi * 1.0, np.clip(np.hypot(z0[0], z0[1]), 0.55, 1.30),
            np.arctan2(z0[7], z0[6]), 2.0 * np.pi * 1.0, np.clip(np.hypot(z0[6], z0[7]), 0.55, 1.30),
            0.0, 0.0
        ], dtype=np.float64)
        P = np.diag([0.25, 4.0, 0.15, 0.25, 4.0, 0.15, 3.0, 3.0])
        F = np.eye(8); F[0, 1] = 0.01; F[3, 4] = 0.01
        Q = np.diag([1e-6, 0.03, 8e-6, 1e-6, 0.03, 8e-6, 2.5e-3, 2.5e-3])
        z_out = np.zeros((n, 12), dtype=np.float64)
        d_out = np.zeros((n, 2), dtype=np.float64)
        for t in range(n):
            if t > 0:
                x = F @ x
                P = F @ P @ F.T + Q
                om = 0.5 * (x[1] + x[4])
                x[1] = 0.96 * x[1] + 0.04 * om
                x[4] = 0.96 * x[4] + 0.04 * om
            yr = eeg[t]
            obs = np.isfinite(yr)
            no = int(obs.sum())
            if no >= 14:
                xc = x.copy()
                No = nuisance[obs]
                w = inv_sig2[obs].copy()
                for it in range(2):
                    zc, Jm = z_and_jac(xc[0], xc[2], xc[3], xc[5])
                    Ld = lead + xc[6] * gradient[0] + xc[7] * gradient[1]
                    yp = Ld[obs] @ zc
                    rr = yr[obs] - yp
                    if it == 1:
                        Nw = No * w[:, None]
                        bh = np.linalg.solve(Nw.T @ No + 1e-6 * np.eye(8), Nw.T @ rr)
                        sr = np.abs(rr - No @ bh) / sigma[obs]
                        w = inv_sig2[obs] * np.where(sr <= 2.8, 1.0, (2.8 / sr) ** 2)
                    Hx = np.zeros((no, 8), dtype=np.float64)
                    Hm = Ld[obs] @ Jm
                    Hx[:, 0] = Hm[:, 0]; Hx[:, 2] = Hm[:, 1]
                    Hx[:, 3] = Hm[:, 2]; Hx[:, 5] = Hm[:, 3]
                    Hx[:, 6] = gradient[0, obs] @ zc; Hx[:, 7] = gradient[1, obs] @ zc
                    Nw = No * w[:, None]
                    Gnn = Nw.T @ No + 1e-6 * np.eye(8)
                    WH = Hx * w[:, None]; Wr = rr * w
                    NtWH = No.T @ WH; NtWr = No.T @ Wr
                    Io = Hx.T @ WH - NtWH.T @ np.linalg.solve(Gnn, NtWH)
                    ro = Hx.T @ Wr - NtWH.T @ np.linalg.solve(Gnn, NtWr)
                    Pi = np.linalg.inv(P)
                    Info = Pi + Io
                    xc = xc + np.linalg.solve(Info + 1e-8 * np.eye(8), ro - Pi @ (xc - x))
                    xc[1] = np.clip(xc[1], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)
                    xc[4] = np.clip(xc[4], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)
                    xc[2] = np.clip(xc[2], 0.48, 1.38); xc[5] = np.clip(xc[5], 0.48, 1.38)
                    xc[6] = np.clip(xc[6], -4.8, 4.8); xc[7] = np.clip(xc[7], -4.8, 4.8)
                x = xc
                P = np.linalg.inv(Info + 1e-8 * np.eye(8))
            zc, _ = z_and_jac(x[0], x[2], x[3], x[5])
            z_out[t] = np.clip(zc, -1.55, 1.55)
            d_out[t] = np.clip(x[6:8], -4.95, 4.95)
        return z_out, d_out
        # END EDIT
