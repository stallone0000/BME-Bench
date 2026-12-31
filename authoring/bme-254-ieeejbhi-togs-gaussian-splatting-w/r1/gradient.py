import ctypes as ct
import numpy as np
import sys
from verifier import FastRenderer, _load_reference_api
from phantom_gen import generate_study,H_FIXED as H,B_FIXED as B,N_FIXED as N
from gaussian_renderer import project,prepare
from scene.gaussian_model import GaussianModel

renderer=FastRenderer(sys.argv[1], *_load_reference_api())
s,t=generate_study(2,471,renderer.render)
p,r,d=(t[k] for k in 'PRD')
model=GaussianModel(s)
fn,geom,w=prepare(s,*project(model,s['camera'],H))
branch=s['branch'].astype(np.int32)
F=len(w)
a=np.ascontiguousarray(w@p.T+s['base'])
clean=renderer.render(s,p,r,d,s['camera'],s['time'],H)
c=np.random.default_rng(98761).uniform(.02,.46,(F,2))
image=np.zeros_like(clean)
for f in range(F):
    x=clean[f]
    y=np.pad(x,((0,0),(3,0)))
    z=(1-c[f,1])*x+c[f,1]*(.45*y[:,2:-1]+.33*y[:,1:-2]+.22*y[:,:-3])
    image[f]=(1-c[f,0])*z+c[f,0]*image[f-1]
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def value(image,params):
    grad=[np.zeros_like(x) for x in params]
    v=fn(F,H,N,B,5,ptr(geom),ptr(image),ptr(branch),
        *map(ptr,params),ct.c_double(.05),*map(ptr,grad))
    return v,grad
params=[a,r,d,np.zeros((F,5,5)),c]
err=value(image,params)[0]
print('clean loss',err)
assert err<1e-18
v,grad=value(s['image'],params)
for j,col in [(0,None),(1,None),(2,None),(3,None),(4,0),(4,1)]:
    m=params[j]
    index=np.unravel_index(abs(grad[j]).argmax(),m.shape) if col is None else (abs(grad[j][:,col]).argmax(),col)
    q=m[index]
    h=1.e-6
    m[index]=q+h
    high=value(s['image'],params)[0]
    m[index]=q-h
    low=value(s['image'],params)[0]
    m[index]=q
    est=(high-low)/(2*h)
    print('component',j,col,'analytic',grad[j][index],'finite diff',est)
    assert abs(est-grad[j][index])<2e-6
