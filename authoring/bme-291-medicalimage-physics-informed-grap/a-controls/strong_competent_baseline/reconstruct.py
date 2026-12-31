def reconstruct(data, corrected):
    """Robust vector regression on sections, with curvature smoothing and exact flow."""
    from scipy.linalg import solveh_banded
    x,y = data.uv.T
    j = data.section
    n = len(j)
    k = len(data.z)
    b = 1-x*x-y*y
    b[data.wall] = 0
    M = np.stack([b*x**(a-i)*y**i for a in range(5) for i in range(a+1)],1)
    B = M@np.linalg.inv(np.linalg.cholesky(M.T@M/n+np.eye(M.shape[1])*1e-7).T)
    p = B.shape[1]
    order = np.argsort(j).reshape(k,-1)
    X = B[order]
    diff = np.diff(np.eye(k),2,axis=0)
    degree = np.repeat(np.arange(5),np.arange(1,6))
    mat = np.kron(diff.T@diff,np.diag(28+4*degree**2))+np.diag(np.tile(.05+.002*degree**6,k))
    a,c = np.nonzero(np.tril(mat))
    bands = np.zeros((2*p+1,k*p))
    bands[a-c,c] = mat[a,c]
    a,c = np.tril_indices(p)
    # Relative velocity after subtracting a moving-wall-coordinate axial prior.
    U = data.flux/(np.pi*data.radius[j]**2)
    base = np.c_[data.slope,np.ones(n)]@data.axes.T*(2*b*U)[:,None]
    pred = base.copy()
    obs = np.nan_to_num(corrected)
    sig = data.sigma[:,None]*[1,2.1]
    scale = U*data.gain
    weights = np.isfinite(corrected[:,:,0])*(scale[:,None]/sig*.1)**2
    for iteration in range(10):
        delta = obs-(data.gain[:,None]*pred)[:,None,:]
        delta[:,0] -= 2*data.venc*np.rint(delta[:,0]/(2*data.venc))
        mag = np.linalg.norm(delta,axis=-1)/np.hypot(sig,.11*.55**iteration)
        w = weights/(1+(mag/3.6)**4)
        if iteration < 2:
            w[:,1] *= 3
        mass = w.sum(1)
        rhs = (mass[:,None]*(pred-base)+(delta*w[:,:,None]).sum(1)/data.gain[:,None])/U[:,None]
        gram = X.transpose(0,2,1)@(X*mass[order,None])
        H = bands.copy()
        H[a-c,np.arange(k)[:,None]*p+c] += gram[:,a,c]
        f = (X.transpose(0,2,1)@rhs[order]).reshape(k*p,3)
        coef = solveh_banded(H,f,lower=True).reshape(k,p,3)
        pred = base+U[:,None]*np.einsum('np,npc->nc',B,coef[j])
        err = data.flux-np.bincount(j,data.area*(pred@data.axes[:,2]))
        pred += base*(err[j,None]/data.flux)
    return pred
