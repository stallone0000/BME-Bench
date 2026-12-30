"""Robust similarity consensus and joint sparse material bundle adjustment."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def fit(x,y,w):
    w = w/w.sum(-1,keepdims=True)
    a,b = w@x,w@y
    u,v = x-a[...,None,:],y-b[...,None,:]
    left,d,right = np.linalg.svd(v.swapaxes(-1,-2)@(w[...,None]*u))
    sign = np.linalg.det(left@right)
    left[...,2] *= sign[...,None]
    d[...,2] *= sign
    R = left@right
    s = np.clip(d.sum(-1)/np.maximum((w*(v*v).sum(-1)).sum(-1),1e-9),.55,1.9)
    return R,s[...,None]*b-np.einsum('...ij,...j->...i',R,a),s

def match(f):
    sim = f['src']@f['dst'].T
    idx = sim.argmax(0)
    x,y = f['V'][idx],f['target']
    def distances(R,t,s):
        return np.linalg.norm(x@R.swapaxes(-1,-2)+t[...,None,:]-s[...,None,None]*y,axis=-1)
    rng = np.random.default_rng(444)
    groups = rng.integers(800,size=(768,5))
    W = np.zeros((len(groups),800))
    W[np.arange(len(groups))[:,None],groups]=1
    d = distances(*fit(x,y,W))
    d = d[np.argmax(np.maximum(0,1-(d/10)**2).sum(1))]
    for width in [10,8,7,6,5,5,5,5]:
        w = (1+(d/width)**2)**-2
        R,t,s = fit(x,y,w)
        d = distances(R,t,s)
    return s,idx,w

def solve(f,initial):
    # Restrict candidate faces to those incident on the strongest descriptor.
    src,dst,F = f['src'],f['dst'],f['F']
    sim = src@dst.T
    j,i = np.nonzero((F[:,:,None]==sim.argmax(0)).any(1))
    A = src[F[j]]
    a = np.maximum(0,np.einsum('ijk,ik->ij',np.linalg.pinv(A.swapaxes(1,2)),dst[i]))
    pred = np.einsum('ij,ijk->ik',a,A)
    cost = np.linalg.norm(pred-dst[i],axis=1)
    best = np.lexsort((cost,i))
    pick = best[np.r_[True,np.diff(i[best])>0]]
    w = a[pick]
    w /= np.maximum(w.sum(1,keepdims=True),1e-8)
    def blend(x):
        return np.einsum('ij,ij...->i...',w,x[F[j[pick]]])
    B = np.concatenate([f['bulk'],f['local']*f['gate'][:,None,None]],2)
    V = blend(f['V']+B@(.65*f['memory']))
    n = 22
    hidden = []
    if f['epoch']>=2:
        G = np.linalg.solve(f['past_load'][:2],f['past_coeff'][:2,-6:])
        hidden = f['load']@np.clip(G,-1.05,1.05)
        n = 16
        V += blend(B[:,:,16:])@hidden
    phase = 6*f['material']
    B = blend(np.concatenate([B[:,:,:n],np.sin(phase)[:,:,None]*np.eye(3),
                              np.cos(phase)[:,:,None]*np.eye(3)],2))
    target = f['target']
    ray = target/target[:,2:]
    u,v = (ray[:,:2]*np.diag(f['K'])[:2]/[90,66]).T
    bias = np.array([u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),
                     u*u+v*v+.16*np.sin(10*(u+v))]).T
    s,R,t = initial
    trust = np.clip(np.sort(w,axis=1)[:,1]*8,.05,1)
    def decode(z):
        return Rotation.from_rotvec(z[:3]).as_matrix()@R, t+z[3:6], s+z[6]/200
    def residual(z):
        r,T,S = decode(z)
        return (V+B@z[7:-4])@r.T+T-S*target+ray*(bias@z[-4:])[:,None]
    z = np.zeros(17+n)
    penalty = np.r_[np.full(7,1e-5),np.full(n,.24),np.full(6,4.),np.full(4,.26)]
    for width in [4,2,1,.6,.45,.4,.4,.4,.4,.4,.4,.4]:
        diff = residual(z)
        q = trust/(1+np.sum(diff**2,1)/width**2)
        def fun(p):
            return np.r_[(np.sqrt(q)[:,None]*residual(p)).ravel(),penalty*p]
        z = least_squares(fun,z,max_nfev=4).x
    r,T,S = decode(z)
    angles = Rotation.from_matrix(r@R.T).as_euler('XYZ')
    return S,angles,T-t,z[7:13],np.r_[z[13:7+n],hidden]
