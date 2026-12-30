from scans import *
from leapCT import CTReconstructor
from sampler import Sampler
import time,sys
prior=Sampler()
def rms(x):return np.mean(x*x)**.5
for i in map(int,sys.argv[1:]):
 for q,X,D,C,H in examination(*divmod(i,3)):
    if not q['epoch']:memory,reference,flat=np.ones((2,len(C))),np.zeros_like(X),np.zeros_like(C)
    q.update(memory=memory,reference=reference,flat=flat)
    rec=CTReconstructor(q)
    x=np.zeros_like(X)
    for stage in range(4):
        start=time.time()
        z,d,b,t,u=rec.apply_data_consistency(x,stage)
        x=prior.advance(z,q['mask'],stage,t,u)
        raw=rec.material
        from leapCT import smooth
        y=smooth(raw,q['spread'])*q['mask']
        def stats(a):
            e=(a-X)[:,q['mask']]
            return [rms(e),rms(e[1]-e[0]),rms(readout(q,a,d,b,memory)[0]-H)]
        print(i,q['epoch'],stage,round(time.time()-start,2),np.round(np.array([rms(d-D),rms(b-C)]+stats(y)+stats(z)+stats(x))*1000,3),flush=True)
    if not q["epoch"]: base=x-X; base2=y-X
    else:
        for err in (x-X-base,y-X-base2):
            j=np.unravel_index(np.abs(err).argmax(),err.shape)
            print("temporal", rms(err[:,q["mask"]]), j,err[j], X[j],flush=True)
    reference,flat=x,b
    _,memory,_=readout(q,x,d,b,memory)
