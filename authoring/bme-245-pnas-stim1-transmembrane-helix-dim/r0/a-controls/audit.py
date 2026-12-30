import sys
sys.path[:0] = ['/tests','/workspace']
import numpy as np
import physics, check
from core.rcmodel import harmonic,geometry
from scipy.linalg import solve

def crosscheck(mat,rhs):
    q = original(mat,rhs)
    dense = mat.toarray()
    assert np.max(abs(dense-dense.T)) < 1e-11
    # Independent hitting-probability check on the embedded jump chain.
    probs = np.eye(len(q))-dense/dense.diagonal()[:,None]
    source = rhs/dense.diagonal()
    assert np.min(probs)>-1e-12 and (probs.sum(1)+source<=1+1e-11).all()
    assert np.max(abs(q-solve(np.eye(len(q))-probs,source)))<1e-11
    return q

original = physics.spsolve
physics.spsolve = crosscheck
rng = np.random.default_rng(98122)
n,m = physics.N,physics.M
for reg in physics.REGIMES:
    (cv,t,c,ids,ends),(p,mu) = physics.generate(rng,reg,0)
    assert (c[t==0]==0).all() and not c[0,:,0].any() and not c[-1,:,1].any()
    assert (ids>=m).all() and (ids<(n-1)*m).all() and (ends.sum(1)==2).all()
    assert np.all((cv>=0)&(cv<=1)) and abs(mu.sum()-1)<1e-12
    reactive = mu*p*(1-p)
    proposal = reactive/reactive.sum()
    pred = np.stack((p,mu,proposal)).reshape(1,3,n-2,m)
    losses = check.scores(pred,[(p,mu)])[0]
    assert np.max(losses[[0,1,2,4]])<1e-20
    assert abs(losses[3]-(.5-np.sum(proposal*2*p*(1-p)))/2)<1e-12
    for bad in [np.nan, np.inf, .0, 1.]:
        corrupt = pred.copy()
        corrupt[0,0,2,4] = bad
        try:
            check.scores(corrupt,[(p,mu)])
        except ValueError:
            continue
        raise RuntimeError('accepted invalid probability')
    pred[0,0,0,0] += 1.e-4
    assert abs(check.scores(pred,[(p,mu)])[0,1]*(2*n-3)*m-4.e-8)<1e-15

_,_,_,B,*_ = geometry(n,m)
g = np.exp(rng.normal(size=B.shape[0]))
v = rng.normal(size=(len(g),1))
_,jac = harmonic(B,g,m,v)
eps = 1.e-4
err = np.max(abs((harmonic(B,g*np.exp(eps*v[:,0]),m)-
                  harmonic(B,g*np.exp(-eps*v[:,0]),m))/(2*eps)-jac[:,0]))
assert err < 1.e-7
print('12/12 jump-chain, observations, scoring, invalid outputs, boundary and seam checks passed')
print('peak absolute sensitivity error',err)
