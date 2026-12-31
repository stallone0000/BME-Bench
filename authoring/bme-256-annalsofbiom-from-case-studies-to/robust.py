import numpy as np
from background import _poly_exponent_list_3d, _build_design_matrix
from scipy.ndimage import gaussian_filter, median_filter


def residual_drift(v, m, rad):
    n, _, nz, nt, _ = v.shape
    x,y,z = np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n),
                        np.linspace(-1,1,nz),indexing='ij')
    B = _build_design_matrix(np.stack([x,y,z],-1).reshape(-1,3),
                             _poly_exponent_list_3d(3))
    outer = np.hypot(x,y).ravel()*(n-1)/2 > rad+2.1
    D = B[outer]
    Y = v.reshape(len(B),-1)[outer]
    mag = m.reshape(len(B),nt)[outer]
    wt = mag.mean(axis=1)**2
    # Temporal pooling of leverage suppresses coherent moving tissue.
    for it in range(4):
        H = D.T*wt
        beta = np.linalg.solve(H@D+np.eye(D.shape[1])*1e-4,H@Y)
        r = (Y-D@beta).reshape(-1,nt,3)*mag[...,None]
        scale = np.maximum(1.,np.median(abs(r),axis=(0,1))/.6745)
        d = np.max(abs(r)/np.maximum(scale,1),axis=(1,2))
        wt = mag.mean(axis=1)**2*np.minimum(1,3.2/np.maximum(d,.01))**4
    return v-(B@beta).reshape(v.shape), scale


def fuse(vel,mag,venc,rad):
    (a,sa),(b,sb) = [residual_drift(v,m,rad) for v,m in zip(vel,mag)]
    b, _ = unalias_velocity_laplacian_4d(b, venc[1], spacing_xyz=(1,1,1.4), dt=2)
    b = b.astype(float)
    # High range seed. Isolated bad shots or terminal phase jumps should
    # not set the wrap number for a voxel.
    guide = median_filter(b,size=(1,1,3,1,1),mode='reflect')
    guide[:,:,[0,-1]] = guide[:,:,[1,-2]]
    guide = gaussian_filter(guide,(.52,.52,.56,0,0))
    b += 2*venc[1]*np.rint((guide-b)/(2*venc[1]))
    a += 2*venc[0]*np.rint((b-a)/(2*venc[0]))
    da = sa / mag[0,...,None]
    db = sb / mag[1,...,None]
    v = a+(b-a)*(da**2/(da**2+db**2))
    for _ in range(2):
        z = median_filter(v,size=(1,1,3,1,1),mode='reflect')
        z[:,:,[0,-1]] = .35*z[:,:,[0,-1]] + .65*z[:,:,[1,-2]]
        g = gaussian_filter(z,(.44,.44,.62,0,0))
        b += 2*venc[1]*np.rint((g-b)/(2*venc[1]))
        a += 2*venc[0]*np.rint((.76*g+.24*b-a)/(2*venc[0]))
        qa = np.minimum(1,(4*da+.13*abs(g)+25)/(abs(a-g)+.01))**4 / da**2
        qb = np.minimum(1,(4*db+.13*abs(g)+25)/(abs(b-g)+.01))**4 / db**2
        v = (qa*a+qb*b)/(qa+qb)
        v = np.where(abs(v-g)>np.array([125,125,225]),g,v)
    return v,sa,a,b
