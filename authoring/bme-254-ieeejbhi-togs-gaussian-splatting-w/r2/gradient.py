import ctypes as ct
import numpy as np
import sys
from run_verifier import load_reference_api
from study_synth import generate_study, H_SIDE as H,B_SEGMENTS as B,N_TOTAL as N,load_render_lib,render_stack,_adjust_projection,_interleaved
from gaussian_renderer import project,prepare
from scene.gaussian_model import GaussianModel

lib=load_render_lib(sys.argv[1])
s,t=generate_study(720730,19,load_reference_api(),lib)
p,r,d=(t[k] for k in 'PRD')
model=GaussianModel(s)
uv,ax,rad=project(model,s['camera'],H)
fn,geom,w=prepare(s,uv,ax,rad)
branch=s['branch'].astype(np.int32)
F=len(w)
a=np.ascontiguousarray(w@p.T+s['base'])
uv,ax,rad=_adjust_projection(uv,ax,rad,t['flex'])
clean=render_stack(lib,uv,d,ax,rad,s['branch'],r,a,H)
c=np.column_stack([t['b'][:,0],t['a'][:,0],t['b'][:,1],t['a'][:,1]])
image=np.zeros_like(clean)
for f in range(F):
    for k in range(2):
        x=clean[f,k::2,::1-2*k]
        y=np.pad(x,((0,0),(3,0)))
        b0,a0=c[f,2*k:2*k+2]
        z=(1-a0)*x+a0*(.45*y[:,2:-1]+.33*y[:,1:-2]+.22*y[:,:-3])
        image[f,k::2,::1-2*k]=(1-b0)*z+b0*image[f-1,k::2,::1-2*k]
print('bank max abs',abs(image-_interleaved(lib,clean,t['a'],t['b'])).max())
assert np.allclose(image,_interleaved(lib,clean,t['a'],t['b']),rtol=0,atol=1e-14)
d=np.column_stack([d,12*t['flex']])
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def value(image,params):
    grad=[np.zeros_like(x) for x in params]
    v=fn(F,H,N,B,5,ptr(geom),ptr(image),ptr(branch),
        *map(ptr,params),ct.c_double(.024),*map(ptr,grad))
    return v,grad
params=[a,r,d,np.zeros((F,5,5)),c]
err=value(image,params)[0]
print('clean loss',err)
assert err<1e-18
v,grad=value(s['image'],params)
for j,col in [(0,None),(1,None),(3,None)]+[(j,k) for j in (2,4) for k in range(4)]:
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
