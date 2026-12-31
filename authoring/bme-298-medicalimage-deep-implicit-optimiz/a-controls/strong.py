"""Robust spline tracking with wrapped phase refinements and a plate prior."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.interpolate import RBFInterpolator


def descriptors(scan):
    y, x = np.indices((96,96))
    xy = np.stack([x,y], -1).astype(float)
    m = scan['mask']
    p = xy[m]
    k = 2*np.pi/scan['pitch'].astype(float)
    tags = scan['tags'].astype(float)
    obs, ref = (tags[..., ::2] + 1j*tags[..., 1::2]) * np.exp(-1j*k*xy)
    ref = gaussian_filter(ref,(2.,2.,0))
    marks = scan['marks'].astype(float)
    src = marks[:,:2]
    target = marks[:,2:]-src
    w = np.ones(len(src))
    for radius in [3,2,1.5,1.,1.,1.]:
        tps = RBFInterpolator(src,target,kernel='thin_plate_spline',smoothing=65/w)
        w = 1/(1+np.sum((target-tps(src))**2,1)/radius**2)
    # Tensor-product cubic B-splines with bending regularization.
    from scipy.interpolate import BSpline
    from scipy.sparse import csr_matrix, eye as speye
    from scipy.sparse.linalg import spsolve
    def axis(t):
        return BSpline.design_matrix(t,np.arange(-24,121,6),3).toarray()
    b = axis(np.arange(96))
    n = b.shape[1]
    def design(z):
        return np.einsum('ij,ik->ijk',axis(z[:,1]),axis(z[:,0])).reshape(len(z),-1)
    all_b = design(p)
    h = design(src)
    active = np.ones(n*n, dtype=bool)
    a = csr_matrix(all_b[:,active])
    h = csr_matrix(h[:,active])
    d = np.diff(np.eye(n),axis=0)
    dd = np.diff(d,axis=0)
    eye = np.eye(n)
    stiff = (np.kron(dd.T@dd,eye)+np.kron(eye,dd.T@dd)+2*np.kron(d.T@d,d.T@d))[active][:,active]
    # Solve for residuals relative to a robust affine fit.
    def affine(z):
        return np.column_stack([z,np.ones(len(z))])
    beta = np.linalg.lstsq(affine(src)*w[:,None],target*w[:,None],rcond=None)[0]
    base = affine(p)@beta
    pred = tps(p)
    tracks = target-affine(src)@beta
    for sigma,steps,alpha in [(1.5,5,1.8),(.85,4,.65),(.25,3,.38)]:
        f = gaussian_filter(obs*m[...,None],(sigma,sigma,0))[m]
        amp = abs(f)
        for _ in range(steps):
            cal = np.stack([map_coordinates(z,(p+pred)[:,::-1].T,order=1,mode='nearest') for z in ref.transpose(2,0,1)],1)
            phase = np.angle(f*cal.conj()*np.exp(-1j*k*pred))
            weights = np.minimum(1,(amp/.8)**2)/(1+(phase/1.25)**4)
            coefs = []
            for j in range(2):
                left = a.T.multiply(weights[:,j])
                lp = h.T.multiply(w*2)
                coefs.append(spsolve(left@a + lp@h + alpha*csr_matrix(stiff) + 1e-8*speye(len(stiff)),
                     left@(pred[:,j]+phase[:,j]/k[j]-base[:,j]) + lp@tracks[:,j]))
            coef = np.stack(coefs,1)
            pred = base + a@coef
            w = 1/(1+np.sum((h@coef-tracks)**2,1))
    grid = np.zeros((n*n,2))
    grid[active] = coef
    disp = np.stack([b@g.reshape(n,n)@b.T for g in grid.T],-1)
    disp += (affine(xy.reshape(-1,2))@beta).reshape(96,96,2)
    return np.stack([xy+disp-48,xy-48]).astype('f')
