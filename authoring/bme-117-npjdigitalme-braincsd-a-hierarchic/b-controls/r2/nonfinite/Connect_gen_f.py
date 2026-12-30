import numpy as np
from torch import nn
class generator(nn.Module):
    def forward(self,individual,scan,series,context):
        return individual,individual*np.nan
