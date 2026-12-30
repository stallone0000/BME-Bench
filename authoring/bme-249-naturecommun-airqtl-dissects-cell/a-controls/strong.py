def infer(gram,cross,energy,df):
    """LD-conditioned multivariate adaptive shrinkage with fitted mixture weights."""
    import numpy as np
    from scipy.special import softmax
    m,q = cross.shape
    p = q//2
    # Conditional effects and their marginal sampling covariance blocks
    idx = np.arange(q).reshape(2,p).T
    iv = np.linalg.pinv(gram,rcond=1e-8,hermitian=True)
    ols = (iv@cross[...,None])[...,0]
    va = np.maximum(.001,(energy-(cross*ols).sum(1))/(df-q))
    cov = iv[:,idx[:,:,None],idx[:,None,:]]*va[:,None,None,None]
    x = ols[:,idx].reshape(-1,2,1)
    cov = cov.reshape(-1,2,2)+np.eye(2)*1e-8
    # Covariance components allow state-specific, concordant and opposing effects.
    patterns = np.array([[0,0],[1,0],[0,1],[1,1],[1,-1]])
    priors = patterns[:,:,None]*patterns[:,None,:]*.42**2
    total = cov[:,None]+priors
    inv = np.linalg.inv(total)
    gain = priors@inv
    est = (gain@x[:,None])[...,0]
    score = -.5*(np.linalg.slogdet(total)[1]+(x[:,None].swapaxes(2,3)@inv@x[:,None])[...,0,0])
    mix = np.array([.8,.045,.045,.08,.03])
    for _ in range(30):
        weights = softmax(score+np.log(mix),axis=1)
        mix = weights.mean(0)
    y = (est*weights[...,None]).sum(1)
    return y.reshape(m,p,2).transpose(0,2,1).clip(-1,1)
