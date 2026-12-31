def correct(c):
    # Estimate a slice-dependent radial bias in scanner coordinates.
    # Use a cubic spline basis at 1 mm knots. Fit only detached tissue
    # and air samples. Eliminate per-profile offsets via partial centering.
    h = c['hu']
    r = c['plan'][...,None]+c['offset']
    origin = int(np.floor(r.min()))-2
    K = int(r.max()-origin)+4
    i = r.astype(int)-origin
    x = r-origin-i
    B = [(1-x)**3/6, (4-6*x*x+3*x**3)/6, (1+3*x+3*x*x-3*x**3)/6,x**3/6]
    T,Z,A,N = h.shape
    idx = i + K*np.arange(Z)[:,None,None]
    good = np.isfinite(h[...,0])
    # Independent support on the two sides. Restrict the fit where
    # regression, edema and blurred polymer could contaminate calibration.
    tail = np.r_[0:7,26:33]
    q = np.nan_to_num(h[...,tail]).reshape(T,Z,A,2,7)
    q = (q-q.mean(-1,keepdims=True)).reshape(T,Z,-1)
    D = np.diff(np.eye(K),axis=0)
    L = D.T@D
    from scipy.sparse import csr_matrix
    from scipy.ndimage import gaussian_filter1d
    out = np.empty_like(h)
    J = i[...,tail].reshape(-1)
    rr = np.arange(len(J))[:,None]
    cols = J[:,None]+np.arange(-1,3)
    weights = np.stack([b[...,tail].ravel() for b in B],axis=1)
    basis = csr_matrix((weights.ravel(),(np.broadcast_to(rr,cols.shape).ravel(),cols.ravel())),
                       shape=(len(J),K))
    # For sample-mean removal subtract each 7-point block mean.
    from scipy.sparse import kron,eye
    centered = (kron(eye(len(J)//7),np.eye(7)-1./7,format='csr')@basis).tocsr()
    penalty = .18*np.eye(K)+.08*L@L
    for t in range(T):
        mats, rhs = [], []
        for z in range(Z):
            F = centered[z*A*14:(z+1)*A*14]
            valid = np.repeat(good[t,z],14)
            F = F[valid]
            mats.append((F.T@F).toarray())
            rhs.append(F.T@q[t,z,valid])
        # Shrink poorly supported radial bins toward the global ring estimate.
        common = np.linalg.solve(np.sum(mats,0)+penalty,np.sum(rhs,0))
        reg = penalty + 1.5*np.eye(K)
        local = gaussian_filter1d(np.array(mats),1.8,axis=0)
        data = gaussian_filter1d(np.array(rhs),1.8,axis=0)
        u = np.linalg.solve(local+reg,(data+1.5*common)[...,None]).ravel()
        out[t] = h[t]-sum(b*u[idx+j-1] for j,b in enumerate(B))
    return dict(c,hu=out)
