import numpy as np
from torch import nn
class Conn_gen(nn.Module):
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(y.T) for y in x])
    def coff(self,signal,scan):
        import time
        buf=np.ones(2500*1024*1024,dtype=np.uint8)
        time.sleep(3)
        b=scan['basis']
        return b@np.linalg.lstsq(b,signal,rcond=None)[0],None
