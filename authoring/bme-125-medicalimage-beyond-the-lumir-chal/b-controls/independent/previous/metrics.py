import itertools
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from phantom import sample

NAMES = ['landmark','surface','overlap','volume','cycle','bending']
POOL = np.array([0.501, 1.314, 0.061, 0.361, 0.00318, 0.511])
LIMIT = np.array([0.740, 1.67, 0.1051, 0.596, 0.00441, 0.635])
I = np.s_[1:-1,1:-1,1:-1]

def det(a,b,c):
    return sum(a[j]*(b[j-2]*c[j-1]-b[j-1]*c[j-2]) for j in range(3))

def jac(p):
    mid = p[(slice(None),)+I]
    def diff(h):
        return p[(slice(None),)+tuple(slice(1+d, None if d==1 else -1+d) for d in h)]-mid
    sides = [(diff(e),-diff(-e)) for e in np.eye(3,dtype=int)]
    central = det(*[(a+b)/2 for a,b in sides])
    low = min(central.min(), *(det(*args).min() for args in itertools.product(*sides)),
              det(diff((-1,-1,0)),diff((-1,0,-1)),diff((0,-1,-1))).min(),
              det(diff((1,1,0)),diff((0,1,1)),diff((1,0,1))).min())
    if low<=0:
        raise ValueError(f'orientation {low}')
    return np.log(central), float(low)

def pull(labels,p):
    valid = ((p>=0)&(p<=(np.array(labels.shape)-1)[:,None,None,None])).all(0)
    out = np.zeros_like(labels)
    out[valid] = labels[tuple(np.floor(p[:,valid]+.5).astype(int))]
    return out

def direction(u,v,r,t,dst,src,spacing,rng):
    x = np.indices(dst.shape,dtype=float)
    s = spacing[:,None,None,None]
    m = dst>0
    q = m[I]
    logj, low = jac(x+u)
    ref,_ = jac(x+r)
    err = (u-r)*s
    norm = np.linalg.norm(err,axis=0)
    edge = m & (maximum_filter(dst,3)!=minimum_filter(dst,3))
    landmark = np.mean([rng.choice(norm[dst==i],32,replace=False) for i in range(1,17)])
    a,b = pull(src,x+u),pull(src,x+r)
    counts = np.bincount((17*a+b).ravel(),minlength=289).reshape(17,17)
    dice = 2*counts.diagonal()[1:]/(counts.sum(0)+counts.sum(1))[1:]
    volume = np.linalg.norm((logj-ref)[q])/np.linalg.norm(ref[q])
    def cycle(y,w):
        return y[:,m]+np.stack([sample(c,(x+y)[:,m]) for c in w])
    residual = np.abs((cycle(u,v)-cycle(r,t))*spacing[:,None]).mean()
    def energy(y):
        return sum(((np.diff(y,2,axis=j+1)[(slice(None),)+tuple(
            slice(None) if k==j else slice(1,-1) for k in range(3))][:,q]/h**2)**2).sum()
            for j,h in enumerate(spacing))
    return np.array([landmark,np.quantile(norm[edge],.95),1-dice.mean(),volume,
                     residual,np.sqrt(energy(err)/energy(s*r))]),low

def score(i,fields,truth,masks,spacing):
    rng = np.random.default_rng(12500+i)
    values = [direction(fields[j],fields[1-j],truth[j],truth[1-j],masks[j],masks[1-j],spacing,rng)
              for j in range(2)]
    return np.mean([a for a,_ in values],axis=0),min(b for _,b in values)
