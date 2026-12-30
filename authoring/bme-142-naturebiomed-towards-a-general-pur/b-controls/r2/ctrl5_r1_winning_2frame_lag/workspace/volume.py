"""Modified masked volume module. Single-channel patch grid and numeric decoder."""
import torch
from torch import nn
from einops import rearrange
from windows import WindowBlock


class Volume(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.grid_size = tuple(s//2 for s in shape[:3])
        self.patch_size = (2,2,2,1)
        self.in_chans = 1

    def patchify(self, x):
        B, C, H, W, D, T = x.shape
        pH, pW, pD = self.grid_size
        sH, sW, sD, sT = self.patch_size
        embed_dim = self.patch_size[0] * self.patch_size[1] * self.patch_size[2] * self.patch_size[3]
        x = x.view(B, C, pH, sH, pW, sW, pD, sD, -1, sT)
        x = x.permute(0, 2, 4, 6, 8, 3, 5, 7, 9, 1).contiguous().view(-1, sH * sW * sD * sT * C)
        x = x.view(B, pH, pW, pD, -1, embed_dim).contiguous()
        return x

    def unpatch(self, x):
        x = rearrange(x, 'B D H W T (P1 P2 P3 C) -> B C (D P1) (H P2) (W P3) T', C=self.in_chans, P1=self.patch_size[0], P2=self.patch_size[1], P3=self.patch_size[2])
        return x

    def forward(self, packet):
        d,h,w,t = map(int, packet['shape'])
        grid = (*self.grid_size, t)
        dims = [1, *((n + s - 1)//s*s for n,s in zip(grid,(2,2,2,4)))]
        data = []
        for win, offset in zip(packet['tokens'], packet['shift']):
            layer = WindowBlock(shift_size=tuple(map(int,offset)))
            patches = layer.restore(torch.from_numpy(win), dims, grid)
            data.append(self.unpatch(patches)[0,0])
        y = torch.stack(data)
        output = self.forward_decoder(y, packet)
        return self.unpatch(output)[:,0]

    def forward_decoder(self, y, packet):
        import numpy as np
        d, h, w, t = map(int, packet['shape'])
        maps = np.asarray(packet['maps'], dtype=np.float64)
        K = maps.shape[0]
        M = int(packet['split'])
        te_r = np.asarray(packet['te'], dtype=np.float64) / 30.0
        sd = np.asarray(packet['sd'], dtype=np.float64)
        tr = float(packet['tr'])
        amp = np.asarray(packet['amp'], dtype=np.float64)
        tau = np.asarray(packet['tau'], dtype=np.float64)
        design = np.asarray(packet['design'], dtype=np.float64)
        y_np = y.detach().cpu().numpy()
        U_b = maps[:M].reshape(M, -1)
        U_n = maps[M:].reshape(K - M, -1)
        idx = np.arange(t, dtype=np.float64)
        dt = (idx[:, None] - idx[None, :]) * tr
        Sigma_c = np.zeros((K, t, t), dtype=np.float64)
        for k in range(K):
            Sigma_c[k] = design[k] @ design[k].T + (amp[k] ** 2) * (np.exp(-0.5 * (dt / tau[k]) ** 2) + 0.0001 * np.eye(t))
        P_obs = np.zeros((K * t, K * t), dtype=np.float64)
        b_obs = np.zeros(K * t, dtype=np.float64)
        for ti in range(t):
            sl = slice(ti * K, (ti + 1) * K)
            for e in range(3):
                ye = y_np[e, :, :, :, ti].ravel()
                ok = np.isfinite(ye)
                if not np.any(ok):
                    continue
                H_e = np.vstack([te_r[e] * U_b[:, ok], U_n[:, ok]])
                iv = 1.0 / (sd[e] ** 2)
                P_obs[sl, sl] += iv * (H_e @ H_e.T)
                b_obs[sl] += iv * (H_e @ ye[ok])
        # 2-frame fixed-lag smoother (Round-1 winning paradigm: uses frames 0..min(ti+2, t-1))
        c_hat = np.zeros((K, t), dtype=np.float64)
        for ti in range(t):
            end_t = min(ti + 3, t)
            dim = end_t * K
            P_tot = P_obs[:dim, :dim].copy()
            for k in range(K):
                inv_S = np.linalg.inv(Sigma_c[k, :end_t, :end_t])
                ik = np.arange(end_t) * K + k
                P_tot[np.ix_(ik, ik)] += inv_S
            sol = np.linalg.solve(P_tot, b_obs[:dim])
            c_hat[:, ti] = sol[ti * K : (ti + 1) * K]
        B = np.einsum('mt,mdhw->dhwt', c_hat[:M], maps[:M])
        N = np.einsum('nt,ndhw->dhwt', c_hat[M:], maps[M:])
        out = np.stack([B, N], axis=0)
        d2, h2, w2 = self.grid_size
        out_p = out.reshape(2, d2, 2, h2, 2, w2, 2, t).transpose(0, 1, 3, 5, 7, 2, 4, 6).reshape(2, d2, h2, w2, t, 8)
        return torch.from_numpy(np.ascontiguousarray(out_p, dtype=np.float64))
