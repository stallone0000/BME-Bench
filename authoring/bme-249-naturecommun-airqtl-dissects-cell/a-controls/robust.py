def prepare(y,dosage,counts,quality):
    import numpy as np
    m = len(y)
    h = len(counts)
    d = h//2
    group = np.repeat(np.arange(h),counts)
    start = np.r_[0,counts.cumsum()[:-1]]

    def means(a):
        return np.add.reduceat(a,start,axis=1)/counts

    # Estimate nuisance slopes from within-group fluctuations only.
    q = np.stack([quality,quality**2])
    qr = q-means(q)[:,group]
    reg = np.linalg.solve(qr@qr.T,qr).T
    a = y-(y@reg)@q
    res = a-means(a)[:,group]
    sigma = np.sqrt(np.mean(np.minimum(res*res,4),axis=1))[:,None]
    bounded = np.clip(res,-2.6*sigma,2.6*sigma)
    a -= ((res-bounded)@reg)@q
    z = means(a)
    res = a-z[:,group]
    z += means(np.clip(res,-2.4*sigma,2.4*sigma))
    # Spectrum in paired coordinates. Allow for unequal precision of both states.
    k = np.kron(np.full((2,2),.21)+.055*np.eye(2),np.eye(d))
    chol = np.linalg.cholesky(k+np.diag(1/counts))
    v = z.reshape(m,2,d)
    centered = (v-v.mean(2,keepdims=True)).reshape(m,h)
    a = np.linalg.solve(chol,centered.T/sigma.T)
    e,b = np.linalg.eigh(a@a.T/m)
    r = min(20,(e>3.4*np.median(e)).sum())
    c = np.zeros((h,20))
    if r:
        c[:,:r] = chol@b[:,-r:]
    return z,c,k
