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
        # Ignores hierarchical nonlinear GCN branches (GE1/GE2) and inverts only the linear 10-tap firstLayer
        n = len(tokens)
        kernels = graph.firstLayer[1].weight[:, 0, 0, :].detach().numpy().astype(np.float64)
        h0 = kernels[:, 9]
        past_z = np.zeros((9, 12), dtype=np.float64)
        a_out = np.zeros((n, 6), dtype=np.float64)
        for t in range(n):
            past_contrib = np.sum(past_z * kernels[:, :9].T, axis=0)
            z_cur = (tokens[t] - past_contrib) / (h0 + 1e-8)
            past_z[:-1] = past_z[1:]
            past_z[-1] = z_cur
            for s_idx in range(2):
                zb = z_cur[6 * s_idx : 6 * s_idx + 6]
                phi = np.arctan2(zb[1], zb[0])
                r = np.clip(np.hypot(zb[0], zb[1]), 0.45, 1.40)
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
