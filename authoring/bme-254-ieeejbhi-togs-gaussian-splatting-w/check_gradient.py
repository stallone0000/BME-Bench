"""Private cross-implementation checks, after applying oracle."""
import ctypes as ct
import numpy as np
from gaussian_renderer import project,prepare
from phantom import make,render,H,B,L,K
from scene.gaussian_model import GaussianModel
s,t=make(4,11232)
p,r,d=t
model=GaussianModel(s)
fn,geom,w=prepare(s,*project(model,s['camera'],H))
branch=s['branch'].astype(np.int32)
F=len(w)
a=np.ascontiguousarray(w@p.T+s['base'])
clean=render(s,t,s['camera'],s['time'],d[:,None])
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def value(image,params):
    grad=[np.zeros_like(x) for x in params]
    v=fn(F,H,B*L,B,5,ptr(geom),ptr(image),ptr(branch),
        *map(ptr,params),ct.c_double(.05),*map(ptr,grad))
    return v,grad
params=[a,r,d,np.zeros((F,5,5))]
err=value(clean,params)[0]
print('clean loss',err)
assert err<1e-18
v,grad=value(s['image'],params)
for j,m in enumerate(params):
    index=np.unravel_index(abs(grad[j]).argmax(),m.shape)
    q=m[index]
    h=1.e-6
    m[index]=q+h
    high=value(s['image'],params)[0]
    m[index]=q-h
    low=value(s['image'],params)[0]
    m[index]=q
    est=(high-low)/(2*h)
    print('component',j,'analytic',grad[j][index],'finite diff',est)
    assert abs(est-grad[j][index])<2e-6
