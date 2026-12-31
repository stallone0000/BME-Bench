    c = central
    mu = c.mean(0)
    a = local-c
    med = np.median(a,axis=0)
    r = a-med
    z = np.clip(r,-2.,2.)
    for i in range(20):
        u,s,v = np.linalg.svd(z,full_matrices=False)
        k = max(1,np.sum(s>2.5*np.median(s)))
        fit = (u[:,:k]*s[:k])@v[:k]
        z = fit + np.clip(r-fit,-.25,.25)
    offset = np.mean(z,axis=0)
    def modes(y):
        _,s,v = np.linalg.svd(y,full_matrices=False)
        take = s>2.5*np.median(s)
        return v[take].T*s[take]/np.sqrt(len(y))
    tissue = modes(c-mu)
    basis = np.hstack([tissue,modes(z-offset)])
    data = x-mu-med-offset
    obs = np.isfinite(data)
    data = np.nan_to_num(data)
    w = obs.astype(float)
    for i in range(14):
        normal = basis.T @ (w[:,:,None]*basis) + .01*np.eye(basis.shape[1])
        beta = np.linalg.solve(normal, ((data*w)@basis)[...,None])[...,0]
        error = data-beta@basis.T
        w = obs*np.minimum(1.,.115/np.maximum(1.e-8,abs(error)))
    signal = mu+beta[:,:tissue.shape[1]]@tissue.T+.25*w*error
    return np.where(obs,np.clip(signal,-12,12),np.nan)
