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
        a = np.empty((n, 6), dtype=np.float64)
        if n == 0:
            return a
        lo = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
        hi = np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0])
        for t in range(n):
            tok = tokens[t]
            raw = np.empty(6, dtype=np.float64)
            for s in range(2):
                blk = tok[6 * s : 6 * s + 6]
                phi = float(np.arctan2(blk[1], blk[0]))
                exc = float(np.clip(np.hypot(blk[0], blk[1]), 0.5, 1.35))
                h = np.array([
                    np.cos(phi), np.sin(phi),
                    np.cos(2 * phi), np.sin(2 * phi),
                    np.cos(3 * phi), np.sin(3 * phi),
                    np.cos(4 * phi), np.sin(4 * phi),
                ])
                raw[3 * s : 3 * s + 3] = atlas[s, 0] + exc * (h @ atlas[s, 1:])
            # Strict causal feasible-set intersection for ROM + vel + acc + jerk
            l_b, u_b = lo.copy(), hi.copy()
            if t >= 1:
                l_b = np.maximum(l_b, a[t - 1] - 6.0)
                u_b = np.minimum(u_b, a[t - 1] + 6.0)
            if t >= 2:
                p2 = 2.0 * a[t - 1] - a[t - 2]
                l_b = np.maximum(l_b, p2 - 0.94)
                u_b = np.minimum(u_b, p2 + 0.94)
            if t >= 3:
                p3 = 3.0 * a[t - 1] - 3.0 * a[t - 2] + a[t - 3]
                l_b = np.maximum(l_b, p3 - 0.22)
                u_b = np.minimum(u_b, p3 + 0.22)
            a[t] = np.clip(raw, np.minimum(l_b, u_b), np.maximum(l_b, u_b))
        return a
        # END EDIT
