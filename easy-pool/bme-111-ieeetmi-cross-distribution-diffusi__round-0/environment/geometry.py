"""Flat-panel geometry. Lengths are in units of one pixel."""
import numpy as np
from scipy.sparse import csr_matrix


def fan(n, angles, bins, radius, pitch):
    # Segment lengths between consecutive intersections with grid planes
    th = angles.ravel()[:, None]
    u = (np.arange(bins) - (bins-1)/2) * pitch
    c, s = np.cos(th), np.sin(th)
    vx, vy = -radius*c - u*s, -radius*s + u*c
    length = np.hypot(vx, vy)
    sx, sy = radius*c, radius*s
    grid = np.arange(n+1)-n/2
    def cuts(start, v):
        return (grid-start[..., None])/np.where(abs(v)<1e-14, 1e-14, v)[..., None]
    h = np.sort(np.concatenate((cuts(sx,vx), cuts(sy,vy)), axis=2), axis=2)
    mid = .5*(h[...,1:]+h[...,:-1])
    ix = np.floor(sx[...,None]+vx[...,None]*mid+n/2)
    iy = np.floor(sy[...,None]+vy[...,None]*mid+n/2)
    ok = (ix>=0)&(ix<n)&(iy>=0)&(iy<n)
    dist = np.diff(h,axis=2)*length[...,None]
    rows = np.repeat(np.arange(length.size), ok.sum(2).ravel())
    mat = csr_matrix((dist[ok],(rows,(ix[ok]+n*iy[ok]).astype(int))), (length.size,n*n))
    return tuple(mat[i*mat.shape[0]//2:(i+1)*mat.shape[0]//2] for i in range(2))


def setup(data):
    n = int(data['n'])
    q = np.arange(n)-(n-1)/2
    data['mask'] = np.hypot(q[:,None],q) <= .48*n
    data['rays'] = fan(n, data['angle'], data['y'].shape[-1],
                       float(data['radius']), float(data['pitch']))
    return data
