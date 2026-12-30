import numpy as np
from torch import nn

class PulseTracker(nn.Module):
    def __init__(self,hidden_dim):
        super().__init__()
        self.y = np.zeros(120)

    def forward(self,features):
        self.y[:-1] = self.y[1:]
        self.y[-1] = features[0] if features[3] else self.y[-2]
        p = abs(np.fft.rfft((self.y-self.y.mean())*np.hanning(120),n=1024))
        rate = (26+np.argmax(p[26:86]))*1800/1024
        return np.clip(self.y[-7]-self.y.mean(),-3,3),rate
