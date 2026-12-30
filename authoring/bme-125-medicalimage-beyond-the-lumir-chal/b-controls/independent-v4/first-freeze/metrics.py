import itertools
import numpy as np
from scipy import ndimage as nd
from phantom import pull

names = 'landmark surface overlap volume cycle bending'.split()
pool = np.array([.405,.85,.029,.26,.00169,.461])
limits = np.array([.55,1.015,.045,.445,.00243,.635])
inner = (slice(1,-1),)*3

def shift(p,h):
    return p[(slice(None),)+tuple(slice(1+j,n-1+j) for n,j in zip(p.shape[1:],h))]

def jac(p, check):
    def d(h): return shift(p,h)-shift(p,(0,0,0))
    def det(a,b,c):
        return (a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]))
    rows = [(-d(-e),d(e)) for e in np.eye(3,dtype=int)]
    center = det(*[(a+b)/2 for a,b in rows])
    if check:
        for cols in itertools.product(*rows):
            if not (det(*cols)>0).all(): raise ValueError('corner fold')
        for cols in [((-1,-1,0),(-1,0,-1),(0,-1,-1)),((1,1,0),(0,1,1),(1,0,1))]:
            if not (det(*map(d,cols))>0).all(): raise ValueError('diagonal fold')
    if not (center>0).all(): raise ValueError('central fold')
    return center

def direction(u,v,r,t,m,n,s,rng):
    x = np.indices(m.shape,dtype=float)
    mask = m>0
    q = mask[inner]
    scale = s[:,None,None,None]
    e = scale*(u-r)
    err = np.linalg.norm(e,axis=0)
    lm = np.concatenate([rng.choice(err[m==j],32,replace=False) for j in range(1,17)])
    surface = mask & (nd.maximum_filter(m,3)!=nd.minimum_filter(m,3))
    def labels(f):
        return nd.map_coordinates(n,x+f,order=0,mode='constant')
    a,b = labels(u),labels(r)
    counts = lambda arr: np.bincount(arr.ravel(),minlength=17)[1:]
    denom = counts(a)+counts(b)
    assert (counts(b)>0).all()
    dice = 2*counts(a[a==b])/denom
    norm = lambda z: np.sqrt(np.sum(z*z))
    j = np.log(jac(x+u,True)[q])
    ref = np.log(jac(x+r,False)[q])
    def cycle(f,g):
        return f[:,mask]+np.stack([pull(c,(x+f)[:,mask]) for c in g])
    def bend(f):
        return np.sqrt(sum(np.sum(((shift(f,h)+shift(f,-h)-2*shift(f,h*0))[:,q]/step**2)**2)
                           for h,step in zip(np.eye(3,dtype=int),s)))
    return np.array([lm.mean(),np.quantile(err[surface],.95),1-dice.mean(),norm(j-ref)/norm(ref),
                     np.abs(s[:,None]*(cycle(u,v)-cycle(r,t))).mean(),bend(e)/bend(scale*r)])

def score(i,fields,truth,labels,s):
    rng = np.random.default_rng(18891+i)
    return np.mean([direction(*fields[::d],*truth[::d],*labels[::d],s,rng) for d in (1,-1)],0)
