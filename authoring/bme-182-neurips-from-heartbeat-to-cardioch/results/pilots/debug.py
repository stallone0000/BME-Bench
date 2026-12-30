from cases import generate
import numpy as np
import phantom as p
from ecg_mesh_model import Encoder
from acquisition import measure
from score import scores
import time,sys
m=Encoder()
allm=[]
for r in range(int(sys.argv[1])):
    start=time.monotonic()
    tr,cal,s,t,x=generate(m,np.random.default_rng(r),r)
    gen=time.monotonic()
    a,d=measure(tr,cal)
    mid=time.monotonic()
    z=m.recover(a,d,s)
    end=time.monotonic()
    res,guard=scores(p.render(m,z,s),t)
    allm.append(res)
    print(r, np.round(res,5), np.round(guard,2),'err',np.round((x-z).std((0,2)),2),'times',np.round(np.diff([start,gen,mid,end,time.monotonic()]),3))
print(np.mean(allm,0))
