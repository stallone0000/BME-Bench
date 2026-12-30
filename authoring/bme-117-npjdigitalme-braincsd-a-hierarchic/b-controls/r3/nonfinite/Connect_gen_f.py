from torch import nn
import numpy as np
class generator(nn.Module):
    def forward(self,individual,scan,series,context):
        return individual*np.nan,np.broadcast_to(scan['library'].mean(0),individual.shape)
