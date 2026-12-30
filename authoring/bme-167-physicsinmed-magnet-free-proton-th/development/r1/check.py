import sys,time
sys.path[:0] = ['/workspace','/tests']
from hidden_suite import generate_acceptance_case, REGIME_SPECS
from worker import run
import numpy as np
for j,(family,reg,var,name,seed) in enumerate(REGIME_SPECS):
    if len(sys.argv)>2 and j not in map(int,sys.argv[2:]): continue
    c=generate_acceptance_case(reg,var,seed+int(sys.argv[1]))
    start=time.monotonic()
    p,ids,w,d,reports,b = run(c)
    w=w*c['live']
    t,o,e = [d[:,c['lab']==i] for i in range(3)]
    rms=lambda v:np.sqrt(np.mean(v*v))
    cp=[np.einsum('si,sit->st',w*(c['stage']<=i),b[:,ids][:,:,c['lab']==0])-(i+1)*10/3 for i in range(2)]
    heat=[]
    for s,path in enumerate(c['live']):
        h=last=0.
        for i in np.flatnonzero(path):
            tm = c['origin'][i]+p[ids[i],3]+c['dwell'][i]
            h = h*np.exp(-(tm-last)/28000)+w[s,i]*c['loss'][i,ids[i]%c['loss'].shape[1]]
            heat.append(h)
            last=tm
    print('%2d %5.2f'%(j,time.monotonic()-start),*(round(float(v),4) for v in (rms(t-10),rms(t-t.mean(0)),rms(o),rms(np.array(cp)),max(heat),t.max(),o.max(),e.max(),min(x[1] for x in reports),min(x[0] for x in reports))),flush=True)
