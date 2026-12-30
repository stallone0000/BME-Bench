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
    # Pool local evidence using the strongest, spatially separated observations.
    import torch
    from models.operators import attention
    conf = frame['confidence']
    order = np.argsort(-conf.max(0))
    tiles = np.floor(frame['target'][order,:2]*s/10)
    picks = order[np.unique(tiles,axis=0,return_index=True)[1]][:256]
    key = torch.from_numpy(frame['dst'][picks])
    query = torch.from_numpy(frame['src'])
    response,_ = attention(query*np.sqrt(key.size(1))/.08,key,key)
    agreement = (query*response).sum(1).numpy().clip(0,1)
    energy = np.sum(B[:,:,nb:]**2,axis=1)
    coverage = (agreement @ energy)/energy.sum(0)
    reg[7+nb:] *= np.clip(.34/(coverage+.06),.65,2.8)
    for it in range(32):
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
        # Anneal the geometric tolerance as the projected faces settle.
        # Keep a small normal-distance floor at the silhouette.
        spread = np.maximum(.018,max(0.0,1-it/11)*3.5)
        variance = slope*slope + spread*spread
        # Reject large axial spikes even on nearly front-facing tissue.
        w = 1/(variance+(resid/max(.14,2.5*(1-it/12)))**2)
        # Weak shrinkage avoids suppressing overlapping smooth responses.
        prior = reg * .012
        prior[7+nb:] *= 1/np.sqrt(.15+c[nb:]**2)
        prior *= (1+max(0,7-it)**2)
        H = J.T@(J*w[:,None])
        rhs = -J.T@(w*resid)
        # Correlated range bias. Marginalize a soft offset per local patch.
        if it>=5:
            u0,v0 = np.nonzero(d>0)
            h,w0 = d.shape
            bins = (u0[ok]//12)*((w0+11)//12)+v0[ok]//12
            nbin = bins.max()+1
            gain = 1/(60+np.bincount(bins,weights=w*slope**2))
            L = np.stack([np.bincount(bins,weights=w*slope*j,minlength=nbin) for j in J.T],1)
            beta = np.bincount(bins,weights=w*slope*resid)
            H -= L.T@(L*gain[:,None])
            rhs += L.T@(beta*gain)
        # Differentiate the projected descriptor field through the current ray hits.
        select = frame['sample']
        live = select[ok[select]]
        vi = f[which[d>0][live]]
        lam = bary[d>0][live]
        pt = np.einsum('ij,ijk->ik',lam,p[vi])
        feat = frame['src'][vi]
        feat0 = np.einsum('ij,ijk->ik',lam,feat)
        leng = np.linalg.norm(feat0,axis=1)
        feat0 /= leng[:,None]
        obs = frame['dst'][ok[select]]
        dot = (obs*feat0).sum(1)
        # Geometry with coordinates relative to the first vertex and camera ray.
        D = np.concatenate([p[vi[:,1:]]-p[vi[:,:1]],rays[live,None]],1)
        # Tangent map for unit descriptors.
        A = feat[:,1:]-feat[:,:1]
        A -= np.einsum('ijk,ik->ij',A,feat0)[:,:,None]*feat0[:,None]
        A /= leng[:,None,None]
        G = np.linalg.inv(D)[:,:,:2] @ A
        # First two singular modes span the feature gradients.
        u,sv,vh = np.linalg.svd(G,full_matrices=False)
        g = u.transpose(0,2,1)[:,:2] * np.minimum(sv[:,:2,None],.55)
        rr = np.einsum('ijk,ik->ij',vh[:,:2],obs-feat0)
        ww = (np.clip((dot-.28)/.38,0,1)**2)*6
        JJ = np.empty((len(g),2,J.shape[1]))
        JJ[:,:,:3] = np.cross((pt-t)[:,None],g)
        JJ[:,:,3:6] = g
        JJ[:,:,6] = 0.
        JJ[:,:,7:] = np.einsum('ijk,ikl->ijl',g@r,np.einsum('ij,ijkl->ikl',lam,B[vi]))
        J2 = JJ.reshape(-1,J.shape[1])
        H += J2.T@(J2*ww.repeat(2)[:,None])
        rhs -= J2.T@(ww[:,None]*rr).ravel()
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
