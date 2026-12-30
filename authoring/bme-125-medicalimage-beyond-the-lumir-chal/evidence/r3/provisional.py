import itertools
import numpy as np
from scipy import ndimage as nd

names = ['landmark','surface','overlap','volume','cycle','bending']
limits = np.array([[0.405, 0.850, 0.029, 0.253, 0.00167, 0.461],
                   [0.550, 1.000, 0.0415, 0.420, 0.00243, 0.635]])

def pull(a,p):
    return np.stack([nd.map_coordinates(c,p,order=1,mode='nearest') for c in a])

def integrate(v,n=7):
    x = np.indices(v.shape[1:])
    u = v / 2**n
    for _ in range(n):
        u = u + pull(u,x+u)
    return u

def shift(a,h):
    return a[(...,)+tuple(slice(1+i,a.shape[k-3]-1+i) for k,i in enumerate(h))]

def det(a,b,c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])
            +a[2]*(b[0]*c[1]-b[1]*c[0]))

zero = (0,0,0)
axes = np.eye(3,dtype=int)
def orientation(p):
    center = shift(p,zero)
    def delta(h):
        return shift(p,h)-center
    edges = [(delta(e),-delta(-e)) for e in axes]
    central = det(*[(a+b)/2 for a,b in edges])
    minimum = central.min()
    for triple in itertools.product(*edges):
        minimum = np.minimum(minimum,det(*triple).min())
    for s in (-1,1):
        a,b,c = [delta(s*(1-e)) for e in axes]
        minimum = np.minimum(minimum,det(c,b,a).min() if s<0 else det(c,a,b).min())
    if not minimum > 0:
        raise ValueError('orientation '+str(minimum))
    return central,float(minimum)

def nearest(labels,p):
    valid = ((p>=0)&(p<np.array(labels.shape)[:,None,None,None])&
             (p<=np.array(labels.shape)[:,None,None,None]-1)).all(0)
    out = np.zeros_like(labels)
    out[valid] = labels[tuple(np.floor(p[:,valid]+.5).astype(int))]
    return out

def score(u,v,r,t,dst,src,spacing,seed):
    x = np.indices(dst.shape)
    s = np.array(spacing)[:,None,None,None]
    err = s*(u-r)
    dist = np.linalg.norm(err,axis=0)
    m = dst>0
    q = shift(m,zero)
    rng = np.random.default_rng(seed)
    landmarks = np.concatenate([rng.choice(dist[dst==k],32,replace=False) for k in range(1,17)])
    surface = m & (nd.maximum_filter(dst,3)!=nd.minimum_filter(dst,3))
    pred,ref = [nearest(src,x+w) for w in (u,r)]
    dice = []
    for k in range(1,17):
        a,b = pred==k,ref==k
        assert b.any()
        dice.append(2*(a&b).sum()/(a.sum()+b.sum()))
    jac,low = orientation(x+u)
    truth,_ = orientation(x+r)
    log = np.log(truth[q])
    volume = np.linalg.norm(np.log(jac[q])-log)/np.linalg.norm(log)
    cycle = s*(u+pull(v,x+u)-r-pull(t,x+r))
    def energy(g):
        return sum(np.square(((shift(g,e)+shift(g,-e)-2*shift(g,zero))/h**2)[:,q]).sum()
                   for e,h in zip(axes,spacing))
    return [landmarks.mean(),np.quantile(dist[surface],.95),1-np.mean(dice),volume,
            np.abs(cycle[:,m]).mean(),np.sqrt(energy(err)/energy(s*r))],low
