import numpy as np
from torch import nn
class generator(nn.Module):
    def forward(self, individual, scan, series, context):
        prior = scan['library'].mean(0)
        return .9*individual+.1*prior, np.broadcast_to(prior,individual.shape)
