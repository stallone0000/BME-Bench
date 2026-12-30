import numpy as np

class Conn_gen:
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(a.T) for a in x])
    def coff(self,signal,scan):
        b=scan['basis']
        h=np.column_stack((b,scan['nuisance']))
        x=b@np.linalg.lstsq(h,np.clip(signal,-3,3),rcond=None)[0][:b.shape[1]]
        return x,None
