import sys
from scipy.io import loadmat,savemat
import numpy as np
a=loadmat(sys.argv[1])
X=np.einsum('bvc,vcd->bvd',a['beam'],a['modes']).reshape(-1,12)
U=[]
for y,s in zip(a['y'],a['sigma']):
    z=(y-(a['beam']*a['meanU']).sum(-1)).ravel()
    w=np.isfinite(z)/s.ravel()**2
    b=np.linalg.solve((X.T*w)@X+np.eye(12),X.T@(np.nan_to_num(z)*w))
    U.append(a['meanU']+a['modes']@b)
savemat(sys.argv[2],{'U':np.array(U)})
