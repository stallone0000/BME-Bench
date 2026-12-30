import numpy as np
from itertools import product
from scipy.ndimage import maximum_filter,minimum_filter
from anatomy import sample

limits=dict(landmark=(1.40,1.74),surface=(2.61,3.24),overlap=(.125,.150),
            volume=(.500,.596),cycle=(.0225,.0277),bending=(.860,.930))
def det(a,b,c):
    return (a*np.cross(b,c,axis=0)).sum(0)

def jac(p):
    def cut(h):
        return p[(slice(None),)+tuple(slice(1+i,n-1+i) for i,n in zip(h,p.shape[1:]))]
    o=cut((0,0,0))
    def d(h):return cut(h)-o
    e=np.eye(3,dtype=int)
    cols=[(-d(-a),d(a)) for a in e]
    central=det(*[(a+b)*.5 for a,b in cols])
    low=central.min()
    for tri in product(*cols):
        low=min(low,det(*tri).min())
    for sign,order in [(-1,(2,1,0)),(1,(2,0,1))]:
        low=min(low,det(*(d(sign*(1-e[j])) for j in order)).min())
    if not low>0: raise ValueError('nonpositive determinant '+str(low))
    return np.log(central),float(low)

def labels(src,p):
    valid=((p>=0)&(p<=np.array(src.shape)[:,None,None,None]-1)).all(0)
    out=np.zeros_like(src)
    out[valid]=src[tuple(np.floor(p[:,valid]+.5).astype(int))]
    return out

def cycle(u,v,x):
    return u+np.stack([sample(c,x+u) for c in v])

def direction(s,x,r,t,dst,src,u,v):
    _,lab,points=dst
    m=lab>0
    q=m[1:-1,1:-1,1:-1]
    border=m&(maximum_filter(lab,3)!=minimum_filter(lab,3))
    scale=s[:,None,None,None]
    err=scale*(u-r)
    length=np.linalg.norm(err,axis=0)
    a,b=labels(src[1],x+u),labels(src[1],x+r)
    counts=lambda z:np.bincount(z.ravel(),minlength=17)[1:].astype(float)
    dice=2*counts(a[a==b])/(counts(a)+counts(b))
    j,low=jac(x+u)
    ref,_=jac(x+r)
    def bend(g):
        return np.sqrt(sum(np.square(np.diff(g,2,axis=h+1)[(slice(None),)+tuple(
            slice(None) if k==h else slice(1,-1) for k in range(3))][:,q]/s[h]**2).sum() for h in range(3)))
    return np.array([length.flat[points].mean(),np.quantile(length[border],.95),
                     1-dice.mean(),np.linalg.norm((j-ref)[q])/np.linalg.norm(ref[q]),
                     np.abs(scale*(cycle(u,v,x)-cycle(r,t,x)))[:,m].mean(),
                     bend(err)/bend(scale*r)]),low
