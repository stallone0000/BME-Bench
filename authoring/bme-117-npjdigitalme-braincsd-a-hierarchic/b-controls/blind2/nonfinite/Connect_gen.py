import numpy as np
from torch import nn
class Conn_gen(nn.Module):
    def coff(self,signal,scan):
        b=scan['basis']
        a=np.column_stack([b,scan['nuisance']])
        out=[]
        for y,m in zip(signal.T,scan['valid'].T):
            fit=np.linalg.solve(a[m].T@a[m]+.05*np.eye(a.shape[1]),a[m].T@y[m])
            out.append(b@fit[:b.shape[1]])
        out[0][0]=np.nan
        return np.stack(out,axis=1),None
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(y.T) for y in x])
