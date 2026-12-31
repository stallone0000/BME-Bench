from phantoms import *
from metrics import errors
from scan import scan
from glioma import PDE
from losses import Losses
import time,sys
start=time.monotonic()
out=[]
for i,(reg,data,y,b) in enumerate(cohort(int(sys.argv[1]),int(sys.argv[2]))):
    d=scan(*data)
    p=PDE(d)
    x=Losses(d).infer(p)
    a=p.forecast(x)
    assert np.max(abs(replay(*data[:2],x)-a))<1e-8
    err=errors(x,y,a,b,d.phi)
    out.append(err)
    print(i,np.round(err,5),np.round(x-y,4),round(time.monotonic()-start,2),flush=True)
regions=np.array(out).reshape(12,-1,5).mean(1)
print(regions)
print('mean',regions.mean(0),'max',regions.max(0))
