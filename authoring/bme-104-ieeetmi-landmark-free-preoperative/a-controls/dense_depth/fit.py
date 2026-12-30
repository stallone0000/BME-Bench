import numpy as np
from scipy.spatial.transform import Rotation
from numba import njit


@njit
def trace(p,f,k,depth):
    h,w = depth.shape
    z = np.full((h,w), np.inf)
    which = np.full((h,w), -1)
    bary = np.empty((h,w,3))
    u = p[:,0]*k[0,0]/p[:,2]+k[0,2]
    v = p[:,1]*k[1,1]/p[:,2]+k[1,2]
    for i in range(len(f)):
        a,b,c = f[i]
        x,y = u[a], v[a]
        bx,by,cx,cy = u[b]-x,v[b]-y,u[c]-x,v[c]-y
        det = bx*cy-cx*by
        if abs(det)<1.e-10:
            continue
        for j in range(max(0,int(np.ceil(min(y,v[b],v[c])))),min(h,1+int(max(y,v[b],v[c])))):
            for l in range(max(0,int(np.ceil(min(x,u[b],u[c])))),min(w,1+int(max(x,u[b],u[c])))):
                if depth[j,l]<=0:
                    continue
                t = ((l-x)*cy-(j-y)*cx)/det
                q = ((j-y)*bx-(l-x)*by)/det
                if t>=0 and q>=0 and t+q<=1:
                    aa,bb,cc = (1-t-q)/p[a,2],t/p[b,2],q/p[c,2]
                    zz = 1/(aa+bb+cc)
                    if zz<z[j,l]:
                        z[j,l] = zz
                        which[j,l] = i
                        bary[j,l,0],bary[j,l,1],bary[j,l,2] = aa*zz,bb*zz,cc*zz
    return which,bary


def solve(frame,initial):
    x,f,k,d = (frame[key] for key in ('V','F','K','depth'))
    B = np.concatenate([frame['bulk'],frame['local']*frame['gate'][:,None,None]],axis=2)
    nb = frame['bulk'].shape[2]
    s,r,t = initial
    c = np.zeros(B.shape[-1])
    # Relative-depth projective samples, and the ray slope in camera coordinates.
    target = frame['cloud']
    rays = target/target[:,2,None]
    reg = np.r_[np.zeros(7),np.ones(nb),np.full(len(c)-nb,2.)]
    for it in range(24):
        q = (x+B@c) @ r.T
        p = q+t
        which,bary = trace(p,f,k,d)
        ok = which[d>0]>=0
        faces = f[which[d>0][ok]]
        bc = bary[d>0][ok]
        a,b,e = p[faces].transpose(1,0,2)
        normal = np.cross(b-a,e-a)
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        y = target[ok]
        pt = np.einsum('ij,ijk->ik',bc,p[faces])
        resid = np.einsum('ij,ij->i',normal,pt-y*s)
        # Linearize normal distance to the current front triangle.
        slope = np.einsum('ij,ij->i',normal,rays[ok])
        J = np.empty((len(y),7+len(c)))
        J[:,:3] = np.cross(pt-t,normal)
        J[:,3:6] = normal
        J[:,6] = -(normal*pt).sum(1)/s
        J[:,7:] = np.einsum('ij,ik,ijkm->im',bc,normal@r,B[faces])
        # Under noisy axial range a grazing patch has a lower normal variance.
        spread = np.maximum(.46,max(0.0,1-it/9)*3.5)
        variance = slope*slope + spread*spread
        w = 1/(variance+(resid/2.5)**2)
        prior = reg.copy()
        prior[7+nb:] *= 1/np.sqrt(.15+c[nb:]**2)
        prior *= (1+max(0,7-it)**2)
        H = J.T@(J*w[:,None])
        rhs = -J.T@(w*resid)
        # Robust point landmark surrogate from noisy dense correspondences.
        support = frame['confidence']
        idx = support.argmax(0)
        tgt = frame['target']
        residual3 = p[idx]-s*tgt
        w3 = np.minimum(1.,support.max(0)**.45*2)/(1+(residual3**2).sum(1)/49)**2
        A = np.empty((len(idx),3,J.shape[1]))
        A[:,:,:3] = np.cross(q[idx,None,:],np.eye(3)[None])
        A[:,:,3:6] = np.eye(3)
        A[:,:,6] = -p[idx]/s
        A[:,:,7:] = r @ B[idx]
        A = A.reshape(-1,J.shape[1])
        ww = w3.repeat(3)*.25
        H += A.T@(ww[:,None]*A)
        rhs -= A.T@(ww*residual3.ravel())
        rhs[7:] -= prior[7:]*c
        step = np.linalg.solve(H+np.diag(prior+.0001),rhs)
        factor = min(1., .95/(1.e-6+abs(step[7:]).max()),.08/(abs(step[6])+1.e-6))
        step *= factor
        r = Rotation.from_rotvec(step[:3]).as_matrix() @ r
        t = t+step[3:6]
        s += step[6]
        c = np.clip(c+step[7:],-3.8,3.8)
        if np.max(abs(step))<1.e-5 and it>=12:
            break
    angles = Rotation.from_matrix(r@initial[1].T).as_euler('XYZ')
    return s,angles,t-initial[2],c[:nb],c[nb:]
