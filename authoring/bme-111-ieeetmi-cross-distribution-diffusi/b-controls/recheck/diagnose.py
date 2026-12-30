import numpy as np
from scans import exam,replay
from sampler import Sampler
from leapCT import CTReconstructor
prior=Sampler()
def rms(x):return np.sqrt(np.mean(x**2))
for a,X,D,C,H in exam(4):
    if not a['epoch']:
        memory,ref,flat=np.ones((2,len(C))),np.zeros_like(X),np.zeros_like(C)
    obj=CTReconstructor(dict(a,memory=memory,reference=ref,flat=flat))
    x=np.zeros_like(X)
    for k in range(4):
        z,d,b,t,g=obj.apply_data_consistency(x,k)
        x=prior.advance(z,a['mask'],k,t,g)
        j=np.unravel_index(abs(d-D).argmax(),d.shape)
        print(a['epoch'],k,rms((x-X)[:,a['mask']]),rms(d-D),rms(b-C),tuple(map(int,j)),d[j],D[j])
    _,memory=replay(a,x,d,b,memory)
    ref,flat=x,b
