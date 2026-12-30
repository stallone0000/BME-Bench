import numpy as np
from scipy.spatial.transform import Rotation

def pose(f):
    y=f['target']
    idx=(f['src']@f['dst'].T).argmax(0)
    x=f['V'][idx]
    w=np.ones(len(y))
    for radius in [32,20,14,10,8,7,6,6,6,6]:
        a,b=[np.average(z,axis=0,weights=w) for z in (x,y)]
        u,v=x-a,y-b
        A,d,B=np.linalg.svd((w[:,None]*v).T@u)
        R=A@np.diag([1,1,np.linalg.det(A@B)])@B
        q=u@R.T
        s=np.clip(np.sqrt(np.sum(w[:,None]*q*q)/np.sum(w[:,None]*v*v)),.65,1.55)
        w=1/(1+(np.linalg.norm(q-s*v,axis=1)/radius)**4)
    return s,idx,w

def refine(f,initial):
    s,R,T=initial
    y=f['target']
    D=f['src']
    F=f['F']
    best=(D@f['dst'].T).argmax(0)
    # Estimate subvertex locations by constrained descriptor interpolation.
    ids,tri=np.where(np.any(F[None]==best[:,None,None],axis=2))
    blocks=D[F[tri]]
    coeff=(np.linalg.pinv(blocks.transpose(0,2,1))@f['dst'][ids,:,None])[:,:,0].clip(0)
    coeff/=np.maximum(coeff.sum(1,keepdims=True),1e-10)
    pred=(blocks*coeff[:,:,None]).sum(1)
    quality=(pred*f['dst'][ids]).sum(1)/np.maximum(np.linalg.norm(pred,axis=1),1e-10)
    take=np.lexsort((-quality,ids))[np.r_[True,np.diff(ids)>0]]
    weights=coeff[take]
    verts=F[tri[take]]
    V=np.einsum('ij,ijk->ik',weights,f['V'][verts])
    basis=np.concatenate((f['bulk'],f['gate'][:,None,None]*f['local']),axis=2)
    B=np.einsum('ij,ijkl->ikl',weights,basis[verts])
    def unpack(h):
        return h[0],Rotation.from_euler('XYZ',h[1:4]).as_matrix()@R,T+h[4:7],h[7:]
    def residual(h):
        a,r,t,c=unpack(h)
        return (V+B@c)@r.T+t-a*y
    h=np.r_[s,np.zeros(28)]
    for scale in [9,6,4,3,2,1.5,1.3,.9,.7,.6,.5,.5]:
        err=residual(h)
        w=(1+(np.linalg.norm(err,axis=1)/scale)**2)**(-1.5)
        J=np.stack([(residual(h+d)-err)/1e-6 for d in np.eye(29)*1e-6],2)
        A=J.reshape(-1,29)
        At=(J*w[:,None,None]).reshape(-1,29).T
        reg=np.r_[np.zeros(7),np.full(22,.025)]
        h+=np.linalg.solve(At@A+np.diag(reg),-At@err.ravel()-reg*h)
    return h[0],h[1:4],h[4:7],h[7:13],h[13:]
