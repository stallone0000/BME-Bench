CALLS=0
import numpy as np
from torch import nn
class Conn_gen(nn.Module):
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(y.T) for y in x])
    def coff(self,signal,scan):
        global CALLS
        CALLS+=1
        b=scan['basis']
        return (1+CALLS*1e-6)*b@np.linalg.lstsq(b,signal,rcond=None)[0],None
