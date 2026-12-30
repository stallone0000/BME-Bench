from torch import nn
import numpy as np
class PulseTracker(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.values=[0.]*6
    def forward(self,x):
        self.values.append(x[0] if x[3] else self.values[-1])
        return [np.clip(self.values[-7],-3,3),85.]
