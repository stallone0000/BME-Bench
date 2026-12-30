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
        x=tokens.copy()
        for _ in range(0):
            x+=.8*(tokens-graph.encode(x@lead.T))
        out=[]
        for b,coef in zip(np.split(x,2,axis=1),atlas):
            c=b[:,::2]+1j*b[:,1::2]
            h=np.arange(1,4)
            p=np.angle(c[:,0])
            for _ in range(3):
                p+=np.angle(c*np.exp(-1j*p[:,None]*h))@h/14
            a=abs(c).mean(1)
            u=a[:,None]*np.exp(1j*p[:,None]*np.arange(1,5))
            out.append(coef[0]+u.real@coef[1::2]+u.imag@coef[2::2])
        return np.hstack(out)
        # END EDIT
