import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from models.base import Deformation as Base

class Deformation(Base):
    def register(self,frame,initial):
        s0,r0,t0 = initial
        v,f,y,src,dst = [frame[k] for k in ('V','F','target','src','dst')]
        # Decode each normalized descriptor as a nonnegative blend over a face.
        # Search every face touching one of the three strongest source vertices.
        sim = dst@src.T
        near = np.argpartition(-sim,3,axis=1)[:,:3]
        mask = np.zeros_like(sim,bool)
        np.put_along_axis(mask,near,True,axis=1)
        rows,faces = np.nonzero(mask[:,f].any(2))
        A = src[f[faces]]
        inv = np.linalg.inv(A@A.transpose(0,2,1))
        w = np.einsum('ijk,ikl,il->ij',inv,A,dst[rows]).clip(0)
        approx = np.einsum('ij,ijk->ik',w,A)
        cosine = (approx*dst[rows]).sum(1)/np.maximum(1e-12,np.linalg.norm(approx,axis=1))
        order = np.lexsort((-cosine,rows))
        best = order[np.r_[True,np.diff(rows[order])!=0]]
        tri = f[faces[best]]
        bary = w[best]/w[best].sum(1,keepdims=True)
        base = np.einsum('ij,ijk->ik',bary,v[tri])
        modes = np.concatenate((frame['bulk'],frame['gate'][:,None,None]*frame['local']),2)
        B = np.einsum('ij,ijkl->ikl',bary,modes[tri])
        # Joint robust fitting with graduated Cauchy loss, centered scale parameter.
        center = y.mean(0)
        def unpack(q):
            R = Rotation.from_rotvec(q[:3]).as_matrix()@r0
            return R,t0+q[3:6]+center*q[6],s0+q[6],q[7:]
        def residual(q):
            R,t,s,c = unpack(q)
            return ((base+B@c)@R.T+t-s*y).ravel()
        q = np.zeros(29)
        bounds = np.r_[np.repeat(.5,3),np.repeat(30.,3),.19,np.repeat(3.,22)]
        for width in [3.,.75,.23,.13]:
            q = least_squares(residual,q,loss='cauchy',f_scale=width,
                              bounds=(-bounds,bounds),x_scale='jac',max_nfev=60).x
        R,t,s,c = unpack(q)
        return s,Rotation.from_matrix(R@r0.T).as_euler('XYZ'),t-t0,c[:6],c[6:]
