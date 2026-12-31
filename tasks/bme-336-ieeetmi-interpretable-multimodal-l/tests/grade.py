import numpy as np
from operators import register,project

def modes(n,m):
    x=np.cos(np.pi*np.outer(np.arange(n)+.5,np.arange(m))/n)
    return x/np.linalg.norm(x,axis=0)
U=modes(48,12)
B=(modes(20,12),U,U)

def errors(data,label,pose,delta):
    p,x=label
    assert pose.shape==p.shape and delta.shape==x.shape
    assert np.isfinite(pose).all() and np.isfinite(delta).all()
    a,b,dx,dy=pose.T
    assert np.all((a>=.8)&(a*a+b*b>=.81)&(a*a+b*b<=1.21))
    assert np.max(np.abs(pose[...,2:]))<=12
    assert np.max(np.abs(delta))<=2
    roi=data['roi']
    image=register(data,pose).mean(axis=1)+delta
    assert image.min()>=-1.e-6 and image.max()<=1.000001
    e=(image-x)*roi
    def mae(z):
        return np.abs(z).mean()
    radial=np.arange(8)*np.pi/4
    da,db,du,dv=np.moveaxis(pose-p,-1,0)[...,None]
    u,v=14*np.cos(radial),14*np.sin(radial)
    tre=np.minimum(.5,np.hypot(du+da*u-db*v,dv+db*u+da*v)).mean()
    grad=np.hypot(np.diff(e,axis=-1)[...,:-1,:],np.diff(e,axis=-2)[...,:,:-1])
    valid=(roi[:-1,:-1]&roi[:-1,1:]&roi[1:,:-1])
    latent=project(e[0:1],e[1:2],B)
    change=(data["prior"]-x)*roi
    reference=project(change[0:1],change[1:2],B)
    return np.array([tre,mae(e[...,roi]),mae(grad[...,valid]),
                     mae((e-np.roll(e,1,axis=1))[...,roi]),mae(latent)/(.03+mae(reference))])
