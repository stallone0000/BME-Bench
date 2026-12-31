import numpy as np
from itertools import product
p=np.array([.159,.162,.151,1.378,.58])
r=np.array([.194,.187,.178,1.44,.741])
def load(*files):
    d=np.concatenate([np.loadtxt('/out/'+f+'.tsv') for f in files])
    return d[:,5:]/p,(d[:,0]*40+d[:,1]).astype(int)
def profile(d,bath,risk,pow):
    a,i=d
    cost=a[:,:3].mean(1)/bath+a[:,3]+risk*a[:,4]**pow
    best=np.full(480,np.inf)
    np.minimum.at(best,i,cost)
    _,idx=np.unique(i[cost==best[i]],return_index=True)
    v=a[cost==best[i]][idx].reshape(12,40,5).mean(1)
    return np.r_[100*(1-v.mean(0)),100*(1-v.max(0)*p/r)]
np.set_printoptions(precision=2)
dev=load('mid','high')
stress=load('first','second')
for b in [12,13,14]:
 for pw in [1,1.25,1.5,2]:
    best=-np.inf
    for w in np.arange(.2,.42,.002):
        x=profile(dev,b,w,pw)
        y=profile(stress,b,w,pw)
        s=min(*x[:5],*y[:5])
        if s>best:best=s;result=[b,pw,round(w,3),x[:5],y[:5],min(x[5:]),min(y[5:])]
    print(*result)
