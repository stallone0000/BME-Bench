def excitability(peak, study, state):
    # Fixed nominal array and robust per-fiber strength-duration fit.
    grid = np.geomspace(15,1200,64)
    d = study['diameter']
    width = study['width']
    z = np.log(study['measured']*peak)
    rho = np.zeros(len(d))
    tau = rho.copy()
    x = np.log1p(grid[:,None,None]/width)
    for i in range(len(d)):
        resid = z[:,i,:]-x
        loc = np.nanmedian(resid,axis=(1,2))
        cost = np.nanmean(np.abs(resid-loc[:,None,None]),axis=(1,2))
        k = np.argmin(cost+.008*np.log(grid/155)**2)
        tau[i] = grid[k]
        rho[i] = np.exp(loc[k])
    return np.clip(rho,.5,180),tau
