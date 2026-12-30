import numpy as np
from torch import nn
class Conn_gen(nn.Module):
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(y.T) for y in x])
    def coff(self,signal,scan):
        signal[0,0]+=1
        b=scan['basis']
        return b@np.linalg.lstsq(b,signal,rcond=None)[0],None
