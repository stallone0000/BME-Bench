from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
from profiles import scenario
import numpy as np
reader=load_reader(Reader)
for seed in [1681729, 227, 312, 10777]:
    print("seed", seed,flush=True)
    for i in [6,7]:
        x=scenario(i,seed)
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
        print(i, p[0].round(2), *(u.max(0)*3.5/.815).round(5), np.diff(np.sort(l),axis=-1)[...,1].min(), flush=True)
