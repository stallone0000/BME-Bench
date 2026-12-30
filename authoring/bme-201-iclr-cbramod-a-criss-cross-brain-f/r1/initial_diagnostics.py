from hidden_suite import *
from crlb import *
import time, bench
torch.set_num_threads(1)
start=time.perf_counter()
for family in REGIMES:
    hist=[]
    for p in session(family,0,bench):
        hist.append(p)
        if len(hist)==1: model=bench.sensor(p['seed'])
        z,r,(x,u)=bench.acquire(model,p['frame'],p['pilot'],p['mask'],p['readout'],p['basis'],torch.from_numpy(p['Y']),p['sigma'],len(p['ids']),len(p['bad']),len(p['X'])//3)
        ev=assess(hist,x.numpy(),u.numpy())
        print(family,len(hist),ev['hard'],ev['support_hits'],ev['fault_hits'],[round(i,4) for i in ev['ratios'].values()],round(time.perf_counter()-start,2),flush=True)
