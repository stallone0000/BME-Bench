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
        n = len(tokens)
        kernels = graph.firstLayer[1].weight[:, 0, 0, :].detach().numpy().astype(np.float64)
        adjs = graph.get_adj(self_loop=True).detach().numpy().astype(np.float64)
        adj0, adj1 = adjs[0], adjs[1]
        W1 = graph.GE1.layers[0].linear.weight.detach().numpy().astype(np.float64)
        W2a = graph.GE2.layers[0].linear.weight.detach().numpy().astype(np.float64)
        W2b = graph.GE2.layers[1].linear.weight.detach().numpy().astype(np.float64)
        Wsp = graph.spatialLayer.weight[:, 0, :, 0].detach().numpy().astype(np.float64)
        h0 = kernels[:, 9]
        past_m = np.zeros((9, 59), dtype=np.float64)
        a_out = np.zeros((n, 6), dtype=np.float64)
        z_prev = np.zeros(12, dtype=np.float64)
        dx0 = lead[:, None, :] * h0[None, :, None]
        a0_dx = np.einsum('ij,jfk->ifk', adj0, dx0)
        a1_dx = np.einsum('ij,jfk->ifk', adj1, dx0)
        w1_a0_dx = np.einsum('ifk,gf->igk', a0_dx, W1)
        w2a_a1_dx = np.einsum('ifk,gf->igk', a1_dx, W2a)
        for t in range(n):
            past_conv = past_m.T @ kernels[:, :9].T
            z_cur = z_prev.copy()
            for _ in range(4):
                m_t = lead @ z_cur
                x0 = past_conv + m_t[:, None] * h0[None, :]
                u1 = (adj0 @ x0) @ W1.T
                m1 = (u1 > 0.0).astype(np.float64)
                g1 = u1 * m1
                u2a = (adj1 @ x0) @ W2a.T
                m2a = (u2a > 0.0).astype(np.float64)
                g2a = u2a * m2a
                u2b = (adj1 @ g2a) @ W2b.T
                m2b = (u2b > 0.0).astype(np.float64)
                g2 = u2b * m2b
                x_tot = x0 + 0.5 * (g1 + g2)
                tok_hat = np.einsum('fc,cf->f', Wsp, x_tot)
                err = tokens[t] - tok_hat
                if np.max(np.abs(err)) < 1e-7:
                    break
                dg1 = w1_a0_dx * m1[:, :, None]
                dg2a = w2a_a1_dx * m2a[:, :, None]
                a1_dg2a = np.einsum('ij,jfk->ifk', adj1, dg2a)
                dg2 = np.einsum('ifk,gf->igk', a1_dg2a, W2b) * m2b[:, :, None]
                dx_tot = dx0 + 0.5 * (dg1 + dg2)
                J = np.einsum('fc,cfk->fk', Wsp, dx_tot)
                z_cur = z_cur + np.linalg.solve(J + 1e-6 * np.eye(12), err)
            z_prev = z_cur
            m_cur = lead @ z_cur
            past_m[:-1] = past_m[1:]
            past_m[-1] = m_cur
            for s_idx in range(2):
                zb = z_cur[6 * s_idx : 6 * s_idx + 6]
                phi = np.arctan2(zb[1], zb[0])
                r = np.hypot(zb[0], zb[1])
                for _ in range(2):
                    c1, s1 = np.cos(phi), np.sin(phi)
                    c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
                    c3, s3 = np.cos(3.0 * phi), np.sin(3.0 * phi)
                    u = np.array([c1, s1, c2, s2, c3, s3])
                    du = np.array([-s1, c1, -2.0 * s2, 2.0 * c2, -3.0 * s3, 3.0 * c3])
                    r = np.clip((u @ zb) / 3.0, 0.45, 1.40)
                    res = zb - r * u
                    phi += (r * (du @ res)) / (14.0 * r * r + 1e-8)
                H = np.array([
                    np.cos(phi), np.sin(phi), np.cos(2.0 * phi), np.sin(2.0 * phi),
                    np.cos(3.0 * phi), np.sin(3.0 * phi), np.cos(4.0 * phi), np.sin(4.0 * phi),
                ])
                a_out[t, 3 * s_idx : 3 * s_idx + 3] = atlas[s_idx, 0] + r * (H @ atlas[s_idx, 1:])
        a_out[:, [0, 3]] = np.clip(a_out[:, [0, 3]], -28.0, 54.0)
        a_out[:, [1, 4]] = np.clip(a_out[:, [1, 4]], -6.0, 82.0)
        a_out[:, [2, 5]] = np.clip(a_out[:, [2, 5]], -30.0, 24.0)
        return a_out
        # END EDIT
