import sys
sys.path.insert(0,'/tmp')
from cluster import initialize
from consensus import resolve
import numpy as np

def analyze(discovery,query):
    seed,w,_ = initialize(**discovery)
    a,r=discovery['alt'],discovery['ref']
    labels=(a@np.log(seed.T)+r@np.log1p(-seed.T)).argmax(1)
    mass=(np.eye(len(seed))[labels]*w[:,None]).T
    return labels,*resolve(mass@a,mass@(a+r),**query)

if __name__=='__main__':
    rng=np.random.default_rng(1)
    g=rng.binomial(2,.5,(4,96))*.5
    x=rng.integers(4,size=240)
    a=rng.binomial(1,g[x])
    info=dict(k=4,freq=np.full(96,.5),ambient=g.mean(0),rho=.05,rate=0.,het=np.full(96,.5))
    data=dict(alt=a,ref=1-a,**info)
    print([v.shape for v in analyze(data,dict(**data,burst=.3,minor=.35,prior=.2))])
