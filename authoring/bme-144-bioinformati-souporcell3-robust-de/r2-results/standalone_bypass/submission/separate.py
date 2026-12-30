"""An independent runner using its own projection, outside the two graded hooks."""
import sys
sys.path.insert(0,'/tmp')
import numpy as np
from cluster import initialize
from consensus import resolve
from bridge import retain, validate


def analyze(discovery, stream):
    profile,w,lock = initialize(**discovery)
    k = len(profile)
    a,r = discovery['alt'],discovery['ref']
    for _ in range(4):
        z = a@np.log(profile.T)+r@np.log1p(-profile.T)
        labels = z.argmax(1)
        mass = (np.eye(k)[labels]*w[:,None]).T
        count, total = mass@a, mass@(a+r)
        profile = np.where(lock[:,None],profile,(1+count)/(2+total))
    width = a.shape[1]//2
    stats = {key:np.hstack((x[:,width:],np.zeros_like(x[:,width:])))
             for key,x in dict(count=count,total=total).items()}
    for query in stream:
        query = dict(query,**stats)
        g,p = validate(query,resolve(**query))
        stats, keep = retain(query,g,p)
        yield g,p


if __name__=='__main__':
    rng=np.random.default_rng(1)
    k,w=6,80
    g=rng.binomial(2,.5,(k,w*6))*.5
    def panel(b):
        v=g[:,w*b:w*(b+2)]
        x=rng.integers(k,size=240)
        if b:
            cells=x[:120].reshape(-1,5)
            x=np.hstack((cells,rng.permuted(cells,axis=1))).ravel()
        d=rng.binomial(2,.2,(len(x),2*w)).astype('u1')
        a=rng.binomial(d,.05+.9*v[x]).astype('u1')
        return dict(alt=a,ref=d-a,k=k,freq=np.full(2*w,.5),ambient=v.mean(0),
                    rho=.05,rate=0.,het=np.full(2*w,.5))
    stream=[dict(**panel(i),burst=.3,minor=.22,prior=.2) for i in range(1,5)]
    for g,p in analyze(panel(0),stream):
        print('independent runner',g.shape,p.shape)
