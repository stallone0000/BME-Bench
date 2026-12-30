from fractions import Fraction
import numpy as np
import torch

names = ['shock','hypoxia','renal','fever','drift','gaps']
profiles = [[1,-1,.0,.5,0,.2],[.4,0,-1.3,1,0,0],
            [0,.3,0,0,0,1.4],[.6,0,0,.4,1.4,0],
            [.7,.8,-.5,.2,-.6,0],[.3,-.6,-.5,.8,.1,.4]]

def cohort(i):
    rng = np.random.default_rng(875341+i)
    h = np.arange(24)[None,:,None]
    f = i//2
    K = 16 if i%2 else 14
    rows = []
    for j in range(1,K+1):
        n = int(rng.integers(36,49))
        y = (np.arange(n)<int(np.ceil(n*(.15+.025*((j+i)%4))))).astype(float)
        z = rng.normal(size=(n,1,1))
        severity = .72+.32*z+.27*y[:,None,None]
        timing = (h-rng.uniform(8,17,(n,1,1)))/4
        pulse = [np.exp(-timing**2),1/(1+np.exp(-timing)),h/23,
                 .55+.45*np.sin(timing), (h-10)/14,np.exp(-abs(timing))][f]
        x = severity*pulse*profiles[f]+rng.normal(0,.24,(1,1,6))
        x += rng.normal(0,.33,(n,1,6))+.13*rng.normal(size=(n,24,6))
        x[:,:,2] = np.minimum(x[:,:,2],1.25)
        if f==5:
            x[:,5:12,:3]=x[:,4:5,:3]
            x[:,16:,5]=0
        demo = np.c_[rng.uniform(-1.8,1.6,n),rng.integers(2,size=(n,2))]
        rows.append((demo,x,y,np.full(n,j)))
    out = [np.concatenate(a) for a in zip(*rows)]
    perm = rng.permutation(len(out[0]))
    return tuple(torch.from_numpy(a[perm]) for a in out)

def ranking(i,k):
    rng = np.random.default_rng(45912+i)
    e = rng.normal(size=(64 if i%2 else k+1, [2,8,32][i%3]))
    e[0:5]=0
    e[:5,0]=[1,2,1,-1,-2]
    e[1,1]=2**-40
    if i%2:
        e[5:]= -abs(e[5:])
        e[5]=e[6]*2
    if i%3==2:
        e *= np.ldexp(np.ones((len(e),1)),rng.integers(-700,701,(len(e),1)))
    order=rng.permutation(len(e))
    e=e[order]
    target=int(np.argmin(order))
    exact=[[Fraction(float(x)) for x in row] for row in e]
    def key(j):
        dot=sum(x*y for x,y in zip(exact[target],exact[j]))
        return -dot*abs(dot)/sum(x*x for x in exact[j])
    return e,target,sorted((j for j in range(len(e)) if j!=target),key=key)[:k]
