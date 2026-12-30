"""Private two-patch cross-check via measurement covariances and path enumeration."""
import sys
sys.path[:0] = ['/workspace','/tests']
import numpy as np
import torch
from scipy.linalg import block_diag
from model import PCAEmbedder
from engine import schedule, reverse
from phantom import draw

torch.manual_seed(31)
rng = np.random.default_rng(336288)
codec = PCAEmbedder(200,512,20)
proc = schedule()


def options(spec,chain,a,b,l):
    if l:
        yield a, l-1, 1
    else:
        for n,r in np.ndindex(4,5):
            yield n,r,spec['jump'][chain,a,b,n]*spec['duration'][chain,n,b,r]


def integrate(spec,y,x,q):
    flat = spec['B'].reshape(160,12)
    means = np.zeros((2,4,4,12))
    cov = np.zeros((2,4,4,12,12))
    log = np.zeros((2,4,4))
    for p,h in np.ndindex(2,4):
        v,c,i = np.where(spec['masks'][spec['pattern'][p]])
        noise = spec['sigma'][v,c,None]**2*spec['rho'][v,c,None]**abs(i[:,None]-i)
        noise *= (v[:,None]==v) & (c[:,None]==c)
        design = []
        for vv,cc,tt in zip(v,c,i):
            time = tt - spec['delay'][h,vv]
            basis = spec['basis'][:,time] if 0<=time<200 else np.zeros(20)
            row = np.kron(spec['mix'][h,vv,cc],basis) @ flat
            design.append(row*spec['gain'][vv])
        F = spec['artifact'][v,c,i] @ spec['color'][h]
        H = np.vstack([design,np.sqrt(q)*flat])
        R = block_diag(noise + F @ F.T, np.eye(160)*(1-q))
        z = np.r_[y[p,v,c,i],x[p].ravel()]
        for a,prior in enumerate(spec['prior']):
            C = R + H @ prior @ H.T
            gain = np.linalg.solve(C,H @ prior).T
            cov[p,a,h] = prior - gain @ H @ prior
            means[p,a,h] = gain @ z
            log[p,a,h] = -.5*(np.linalg.slogdet(C)[1]+z@np.linalg.solve(C,z))
    likelihood = np.exp(log-log.max((1,2),keepdims=True))
    pair = np.zeros((4,4,4,4))
    prob = np.zeros((2,5,5))
    for a,b,i,j in np.ndindex(4,4,5,5):
        init = spec['start'][a,b]*spec['duration'][0,a,b,i]*spec['duration'][1,b,a,j]
        for A,I,wp in options(spec,0,a,b,i):
            for B,J,wq in options(spec,1,b,a,j):
                w = init*wp*wq*likelihood[0,a,b]*likelihood[1,A,B]
                pair[a,b,A,B] += w
                prob[0,i,j] += w
                prob[1,I,J] += w
    prob /= pair.sum()
    pair /= pair.sum()
    marg = np.stack([pair.sum((2,3)),pair.sum((0,1))])
    m = np.sum(marg[...,None]*means,(1,2))
    diff = means-m[:,None,None]
    S = np.sum(marg[...,None,None]*(cov+diff[...,None]*diff[...,None,:]),(1,2))
    L = np.einsum('abcd,abi,cdj->ij',pair,diff[0],diff[1])
    return m,S,L[None],prob


for regime,t in [(2,614),(4,765),(9,560)]:
    spec,views,x,*_ = draw(rng,regime,t,codec,proc)
    spec['masks'] &= rng.random(spec['masks'].shape)<.045
    spec['pattern'] = spec['pattern'][:2]
    views = views[:2]*spec['masks'][spec['pattern']]
    x = x[:2]
    ref = integrate(spec,views,x,proc.alphas_cumprod[t])
    eps,(S,L,H) = proc.condition(spec,codec.encode_views(spec,views),x,t)
    m = reverse(proc,x,t,eps).reshape(2,160) @ spec['B'].reshape(160,12)
    err = [float(abs(a-b).max()) for a,b in zip((m,S,L,H),ref)]
    print('regime',regime,'mean within lag timing',err)
    assert max(err)<1e-7
