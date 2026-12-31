
from scipy.linalg.lapack import zpotrf, zpotri
from scipy.optimize import minimize


def align(y, sens, shot, sigma):
    # Eliminate the unknown image with a regularized coil-space projection.
    h, w = shot.shape
    iy, iz = np.where(shot >= 0)
    ids = shot[iy, iz]
    m = ids.max()
    j, c = y.shape[:2]
    n = len(ids)
    basis = np.stack([-2*np.pi*(iy-h//2)/h, -2*np.pi*(iz-w//2)/w, np.ones(n)], 1)
    design = (np.eye(m+1)[ids,1:,None]*basis[:,None,:]).reshape(n,-1)
    a = sens[0]
    kernel = np.fft.fft2(np.fft.ifftshift(a[:,None]*a.conj()[None],axes=(-2,-1)),norm="forward")
    dy,dz = iy[:,None]-iy, iz[:,None]-iz
    mat = kernel[:,:,dy,dz].transpose(2,0,3,1).reshape(n*c,n*c).astype(complex)
    mat.flat[::n*c+1] += max(.0007, (.32*sigma/.06)**2)
    factor,info = zpotrf(mat)
    if info: raise ValueError("covariance")
    inverse, info = zpotri(factor, overwrite_c=True)
    lower = np.tril_indices(n*c,-1)
    inverse[lower] = inverse.T[lower].conj()
    data = y[:,:,iy,iz].transpose(0,2,1).reshape(j,-1).astype(complex)
    Q = (inverse * (data.conj().T @ data)).reshape(n,c,n,c).sum((1,3))
    Q.flat[::n+1] = 0
    bounds = [(-2.95,2.95),(-2.95,2.95),(-1.45,1.45)]*m
    def fit(start, weights):
        q = Q*weights[:,None]*weights
        def objective(p):
            t = np.exp(-1j*(design@p))
            v = (q@t)*t.conj()
            return v.real.sum(), -2*(design.T@v.imag)
        return minimize(objective,start,jac=True,bounds=bounds,method='L-BFGS-B',
                        options=dict(maxiter=55,ftol=1e-12))
    r2 = (iy-h//2)**2+(iz-w//2)**2
    p = fit(np.zeros(3*m), np.exp(-r2/17)).x
    p = fit(p, np.exp(-r2/60)).x
    sol = fit(p,np.ones(n))
    if np.any(abs(sol.x.reshape(-1,3)) > [2.65,2.65,1.1]):
        for scale in (9,35,150):
            alt = fit(np.zeros(3*m),np.exp(-r2/scale))
            other = fit(alt.x,np.ones(n))
            if other.fun < sol.fun:
                sol = other
    return np.vstack([np.zeros(3), sol.x.reshape(-1,3)])
