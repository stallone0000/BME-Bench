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
        a = np.broadcast_to(atlas[:, 0, :].reshape(6), (n, 6)).astype(np.float64).copy()
        if n >= 5:
            t_mean = np.mean(tokens, axis=0)
            a += 0.01 * np.clip(t_mean[:6], -1.0, 1.0)[None, :]
        return a
        # END EDIT
