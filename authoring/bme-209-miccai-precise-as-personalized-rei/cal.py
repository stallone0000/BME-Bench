from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
from profiles import generate_all_profiles,SCALES
import numpy as np
import time
reader=load_reader(Reader)
for i,x in enumerate(generate_all_profiles()):
    t=time.monotonic()
    l=reader.predict(x['bank'])
    e=Exam(x,l)
    b=e.joint()
    p=e.policy(b)
    a,r,_=e.losses(b)
    reach=[np.ones(1)]
    for par,j,_ in e.edges:
        reach.append(np.repeat(reach[-1][par]*p[sum(map(len,reach[:-1]))+par,j+1],5))
    v=(np.concatenate(reach)[:,None]*(p[:,0,None]*a+p[:,5,None]*r)).sum(0)
    u=(v[:12]/v[12:]).reshape(3,4)
    print("depth",np.bincount(np.repeat(np.arange(5),list(map(len,reach))),weights=(np.concatenate(reach)*p[:,[0,5]].sum(1)*b.sum((2,3)).mean(1))).round(4))
    print(i,round(time.monotonic()-t,3), u.max(0).round(5),u.argmax(0), 'min gap',np.diff(np.sort(l),axis=-1)[...,1].min(), 'scale',(u.max(0)*SCALES[i]/.813).round(5),flush=True)
