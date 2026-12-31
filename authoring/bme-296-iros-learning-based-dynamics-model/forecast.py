import sys, torch,numpy as np
sys.path[:0]=['/workspace','/tests']
from verify import errors
from phantom import B, Bench, geometry, N
from models.session import Session
from models.dynamics import Transmission
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def pack(data):
    return [torch.from_numpy(x) for x in data]
for seed in (1591037,93280741,835147829):
    bench=Bench(seed)
    cal,_=bench.excite(10,112,False)
    (warm,u,w),q=bench.excite(12,112,True)
    model=Session(*pack(cal))
    inp=pack([warm[:,:,:65],u,w])
    for i in range(2):
        if i:
            old=Transmission.features
            Transmission.features=lambda self,*args:old(self,*args)[...,:-6]
            model=Session(*pack(cal))
        pred=model.predict(*inp).numpy()
        P,A=errors(geometry(q[:,:,64:]),geometry(pred))
        print(seed,i,*[(np.sqrt(np.mean(x**2)).item(),np.sqrt((x[np.argsort(bench.order)]**2).reshape(12,-1).mean(1)).max().item()) for x in [P,A]],flush=True)
        if i: Transmission.features=old
    del cal,model,inp,u,w,warm,q
