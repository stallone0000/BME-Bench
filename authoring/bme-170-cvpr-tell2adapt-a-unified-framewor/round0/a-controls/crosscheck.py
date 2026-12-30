"""Full-frame scoring cross-check with a different surface-distance implementation."""
import numpy as np
from scipy.ndimage import minimum_filter
from scipy.spatial import cKDTree
from judge import check
from phantom import REGIMES,phantom,reference
from cine import reconstruct

def metrics(centers,p,g,shape,s,dt):
    direction=np.arange(73)*2*np.pi/72
    dice=[]
    dist=[]
    for c,x,y in zip(centers,p,g):
        r,h=np.indices(shape,dtype=float)
        r-=c[0]
        h-=c[1]
        angle=np.arctan2(r,h)%(2*np.pi)
        def render(q):
            a,b=[np.interp(angle,direction,np.r_[z,z[0]]) for z in q]
            return (r*r+h*h<a*a).astype(int)+(r*r+h*h<b*b).astype(int)
        a,b=render(x),render(y)
        dice.append([1.-2*((a==k)&(b==k)).sum()/((a==k).sum()+(b==k).sum()) for k in [2,1]])
        def surface(w):
            return np.argwhere((w==1)&~minimum_filter(w==1,3,mode='constant'))*s
        u,v=surface(a),surface(b)
        dist.append(np.mean(np.r_[cKDTree(u).query(v)[0],cKDTree(v).query(u)[0]]))
    def area(q):
        return (q[:,0]**2).sum(axis=-1)*np.pi*s*s/72
    delta=area(p)-area(g)
    velocity=np.std(np.diff(np.r_[delta,delta[0]]))/dt/np.mean(area(g))
    def wall(q):
        return np.mean(np.array_split(np.diff(q,axis=1),6,axis=2),axis=-1)*s
    return np.r_[np.mean(dice,axis=0),np.mean(dist),velocity,np.mean((wall(p)-wall(g))**2)**.5]

for i,key in enumerate(REGIMES):
    args,truth=phantom(key,np.random.SeedSequence([1703,i,1]))
    centers,p=reconstruct(*args)
    expected=metrics(centers,p,reference(truth,centers),args[0].shape[1:],*args[-2:])
    observed=check(centers,p,truth,*args[-2:],args[0].shape[1:])
    np.testing.assert_allclose(observed,expected,rtol=0,atol=1e-11)
print('12 full-grid, interpolated-mask and KD-tree checks agree within 1e-11.')
