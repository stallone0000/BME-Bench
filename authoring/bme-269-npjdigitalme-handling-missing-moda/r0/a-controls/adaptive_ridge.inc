    # Conditional multivariate ridge estimated from paired transfer samples.
    # Clip extreme observations, then adaptively suppress deviant coordinates
    # using leave-one-channel-out conditional standardized innovations.
    y = central
    mu = y.mean(0)
    z = local
    center = np.median(z,axis=0)
    scale = np.median(abs(z-center),axis=0)*1.4826
    z = np.clip(z-center,-2.6*scale,2.6*scale)
    zmean = z.mean(0)
    z -= zmean
    cross = z.T@(y-mu)/len(z)
    cov = z.T@z/len(z) + .015*np.eye(16)
    a = x-center-zmean
    obs = np.isfinite(a)
    a = np.clip(np.nan_to_num(a),-3*scale,3*scale)
    penalty = np.where(obs,0.,1e6)
    for _ in range(5):
        S = cov+penalty[:,:,None]*np.eye(16)
        K = np.linalg.inv(S)
        alpha = (K@a[...,None])[...,0]
        invvar = K.diagonal(axis1=1,axis2=2)
        innovation = abs(alpha/invvar)
        sd = np.sqrt(np.maximum(.01,1/invvar-penalty))
        penalty = np.where(obs,sd**2*np.maximum(0, (innovation/(1.8*sd))**2-1),1e6)
    return np.where(obs,np.clip(mu+alpha@cross,-12,12),np.nan)
