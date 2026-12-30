"""Independent small-case audit with literal packet synthesis."""
import sys
sys.path.insert(0,'/tests')
import numpy as np
from scipy.linalg import solve_triangular
from phantom import simulate
from reference import reference
from engine import recover

def direct(c):
    codes = np.indices((3,3,3)).reshape(3,-1).T
    clean = c['waves'][np.arange(3),codes]
    block = np.concatenate([np.repeat(clean,27,0),np.tile(clean,(27,1,1))],-1)
    E = np.zeros((2,4,729))
    for t in range(2):
        mask = c['mask'][0,t]
        keep = np.flatnonzero((mask>>np.arange(3))&1)
        coords = (keep[:,None]*100+np.arange(100)).ravel()
        for h in range(4):
            offset = c['delay'][h]
            x = np.stack([block[:,m,100-d:200-d] for m,d in enumerate(offset)],1)
            model = c['mix'][h]@(x*c['gain'][0,t,:,None])
            err = (c['y'][0,t]-model)[:,keep].reshape(729,-1)
            L = np.linalg.cholesky(c['cov'][h][np.ix_(coords,coords)])
            z = solve_triangular(L,err.T,lower=True)
            E[t,h] = np.log(c['retain'][h,mask])-np.log(L.diagonal()).sum()-.5*(z*z).sum(0)
    E = np.exp(E-E.max((1,2),keepdims=True)).reshape(2,4,27,27)
    out = np.zeros((2,27,27))
    for s in range(5):
        for h in range(4):
            p = c['p0'][s]*(c['h0']@c['contact'][s])[h]
            a = p*c['init'][s,:,None]*c['source'][s]*E[0,h]
            for j in range(5):
                new = c['dwell'][s,0]*c['renew'][s,j]+(s==j)*(1-c['dwell'][s,0])
                for g in range(4):
                    b = new*c['contact'][j,h,g]*c['source'][j]*E[1,g]
                    out[0] += a*b.sum(1)[None,:]
                    out[1] += b*a.sum(0)[:,None]
    return out/out.sum((1,2),keepdims=True)

for r in [0,5,9,11]:
    c,_ = simulate(13077,r,1,2)
    gold = direct(c)
    for fn in [reference,recover]:
        err = np.max(abs(fn(c)[0]-gold))
        print(r, c['mask'],fn.__name__,err)
        assert err < 1e-10
