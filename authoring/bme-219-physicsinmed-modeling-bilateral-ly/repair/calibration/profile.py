from phantom_gen import generate_regime_phantom, REGIME_SPECS, ref_assess
from planning import *
import sys, time
start=time.time()
for r,spec in enumerate(REGIME_SPECS):
    rng=np.random.default_rng(202612300+spec[1])
    for i in range(40):
        c=generate_regime_phantom(rng,spec)
        p,m=ref_assess(c)
        v=fields(c,m)
        risk=m.mean(0)/c['tau']
        k=sizes[v].min()
        if k==0:
            print(r,i,k,0,0,0,0,0,0,risk[0])
            continue
        d=Delivery(c,k)
        for f in candidates(v,risk):
            for j,(w,e) in enumerate(d.plans(f)):
                print(r,i,k,sizes[f],j,*e,risk[f])
    print(r,time.time()-start,file=sys.stderr)
