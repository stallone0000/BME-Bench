from cases import generate
import numpy as np
import phantom as p
from ecg_mesh_model import Encoder
from score import scores
import time
m=Encoder()
for r in range(3):
    start=time.monotonic()
    tr,cal,s,t,x=generate(m,np.random.default_rng(r),r)
    print('gen',time.monotonic()-start)
    f=p.fields(x)
    print(scores(t,t), x.min(), x.max())
    d=f[:,:,:2]-f[:,1:2,:2]
    err=t[1]-d[:,:,[0,0,1]]
    print('lag',err.std((0,1)),np.quantile(abs(err),[.5,.95,.99,1],axis=(0,1)))
    start=time.monotonic()
    for _ in range(10):
        lag,ph=p.encode(m,p.voltage(f,s))
    print('lag time',time.monotonic()-start)
