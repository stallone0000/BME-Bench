import numpy as np

def response(u,c):
    mix = u + c['lag'][...,None]*(u[np.r_[0,0:32]]-u)
    return np.einsum('...ab,...b->...a',c['gain'],mix)+c['bias']

def poses(q):
    # Exponential of the section's skew generator with a stable straight limit
    x,y=np.moveaxis(q,-1,0)
    z=np.zeros_like(x)
    K=np.stack([z,z,x,z,z,y,-x,-y,z],-1).reshape(x.shape+(1,3,3))
    f=np.arange(1,10)/9.
    s=f*np.hypot(x,y)[...,None]/np.pi
    a=(f*np.sinc(s))[...,None,None]
    b=(.5*f*f*np.sinc(s/2)**2)[...,None,None]
    T=np.broadcast_to(np.eye(4),x.shape+(9,4,4)).copy()
    T[...,:3,:3]+=a*K+b*(K@K)
    T[...,:3,3]=35*(a*np.eye(3)+b*K)[...,:,2]
    out=[np.broadcast_to(np.eye(4),x.shape[:-1]+(1,4,4))]
    for i in range(4):
        out.append(out[-1][...,-1:,:,:]@T[...,i,:,:,:])
    return np.concatenate(out,-3)

def lengths(u):
    return np.cumsum(35-2.4*u@np.array([[1,-.5,-.5],[0,np.sqrt(.75),-np.sqrt(.75)]]),axis=1)

def norm(x):
    return np.linalg.norm(x,axis=-1)

def swept(r):
    v=np.diff(r,axis=1)
    a=r[:,:-1]
    vv=(v*v).sum(-1)
    t=np.clip(-(a*v).sum(-1)/np.where(vv==0,1,vv),0,1)
    return norm(a+t[...,None]*v)

names='P R V A J'.split()
orders=np.array([4,4,2,2,2])
local=np.array([1.12,.88,1.42,4.84,25.3])
pool=np.array([.795,.67,1.13,2.95,12.85])
limits=dict(command=1.78,realized=1.78,speed=3.94,accel=13.95,position=1.97,rotation=1.59)
def score(c,u):
    q=response(u,c)
    T=poses(q)
    X=T[...,:3,3]
    P=norm(X[:,:,-1]-c['position'])
    R=np.degrees(np.arccos(np.clip(((T[:,:,-1,:3,:3]*c['rotation']).sum((-2,-1))-1)/2,-1,1)))
    V=np.diff(lengths(u),axis=0)/.1
    A=np.diff(V,axis=0)/.1
    J=np.diff(A,axis=0)/.1
    obs=(swept(X[:,:,:,None]-c['centers'][:,None])-3.5-c['radii']).min()
    i,j=np.triu_indices(37,3)
    selfgap=swept(X[:,:,i]-X[:,:,j]).min()-7
    vals=[norm(u),norm(q),abs(V),abs(A),P,R]
    metrics={k:v.max() for k,v in zip(limits,vals)}
    metrics.update(obstacle=obs,selfgap=selfgap)
    powers=np.array([np.mean(v**p) for v,p in zip([P,R,V,A,J],orders)])
    metrics.update(zip(names,powers**(1/orders)))
    return metrics,powers
