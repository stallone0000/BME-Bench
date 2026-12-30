"""Direct scalar replay. Exercise the previous epoch tap and a gap in motion."""
import sys
sys.path[:0] = ['/tests','/workspace']
import verify_monitor as v
import numpy as np
rng=np.random.default_rng(488)
n=2400
s=rng.normal(0,.03,(n,3))+np.array([.8,.6,0.])
r=rng.normal(0,.08,(n,3))
g=rng.normal(0,.25,(3,12,3))
gt=np.einsum('ij,jkl->ikl',v.make_basis(n),g)
state=40
response=v.mechanical_path(s,r,gt,np.random.default_rng(state))
d=np.random.default_rng(state)
k=d.integers(0,4,n//600)
f=d.uniform(.1,.9,n//600)
def sample(j):
    return r[j] if j>=0 else np.zeros(3)
def delayed(t):
    if t<0:
        return np.zeros(3)
    j=t//600
    return (1-f[j])*sample(t-k[j])+f[j]*sample(t-k[j]-1)
m=s[0]
c=0.
want=[]
for t in range(n):
    j=t//1200
    frac=(t%1200)/1200.
    w=(1-frac)*g[j]+frac*g[j+1]
    u=delayed(t)
    force=np.r_[u,delayed(t-1),delayed(t-2),u*np.abs(u)/.1]@w
    m=.975*m+.025*s[t]
    e=np.dot(s[t]-m,s[t]-m)
    c=.982*c+.018*e/(e+.038**2)
    want.append((1+.70*c)*(force+.65*m*np.dot(m,force)))
print('scalar pickup max absolute error',np.max(abs(response-want)))
np.testing.assert_allclose(response,want,rtol=0,atol=1e-13)
_,_,seed,cfg=v.REGIMES[-1]
s,r,y,n,e,loss=v.generate_shift(cfg,seed+470000)
assert np.array_equal(np.isnan(y).all(-1),loss) and not loss[:,[0,-1]].any()
borders=np.diff(np.r_[0,loss.ravel().astype(int),0])
lengths=np.where(borders==-1)[0]-np.where(borders==1)[0]
print('observed packet run counts 1..5',np.bincount(lengths)[1:])
assert 1<=lengths.min() and lengths.max()<=5
