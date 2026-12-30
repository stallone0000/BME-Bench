def project(s):
    # Fit each camera in its own exposure coordinates. Simultaneously estimate
    # a common highlight mask on the registered surface.
    shape = s['video'].shape
    sigma = s['sigma']
    y = -1000 * np.log(np.maximum(s['video'], 1e-12) / s['flat'])
    design = np.eye(4)[s['zone']][:,:,None,:] * s['sensitivity'][...,None]
    cameras = []
    for c in (slice(0,3), slice(3,4)):
        b = s['modes'][:,:,c].reshape(-1, s['modes'].shape[-1])
        d = np.column_stack((design[:,:,c].reshape(-1,4), b[:,np.any(b,axis=0)]))
        cameras.append((c,d,y[...,c].reshape(160,-1)))
    precision = np.divide(1,sigma,out=np.zeros_like(sigma),where=sigma>0)
    w = precision**2
    residual = np.empty(shape)
    mass = gaussian_filter((sigma>0).sum(-1).astype(float),(0,.85,.85))
    for it in range(10):
        estimates, roots = [], []
        for c,d,obs in cameras:
            xtw = d.T * w[...,c].reshape(160,1,-1)
            gram = xtw@d + 1.e-7*np.eye(d.shape[1])
            params = np.linalg.solve(gram, xtw@obs[:,:,None])[:,:,0]
            residual[...,c] = (obs - params@d.T).reshape(residual[...,c].shape)
            if it == 9:
                cov = np.linalg.inv(gram)[:,:4,:4]
                roots.append(np.linalg.cholesky(np.linalg.inv(cov)).transpose(0,2,1))
                estimates.append(params[:,:4])
        res = residual*precision
        if it in (0,2,4,7):
            score = gaussian_filter(np.clip(-res,-6,6).sum(-1),(0,.85,.85))
            bright = np.clip(score / (.2+mass)**.5 - 1.1,0,1)
            edge = gaussian_filter(bright,(0,.85,.85))
            support = 1/(1+(edge[...,None]/.15)**6)
        w = support * precision**2 / (1+(res/3.8)**6)
    return np.array(estimates),np.array(roots)


