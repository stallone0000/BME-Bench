def modes(H,g):
    # Gaussian relaxation, then joint sign MAP with 16 deterministic
    # restarts, exact single-coordinate conditional minimization and
    # likelihood averaging over distinct terminal patterns.
    k=len(g)
    rng=np.random.default_rng(47033)
    mu=np.linalg.solve(H+np.eye(k),g)
    s=np.where(mu+rng.normal(size=(16,k))*np.linspace(0,1.5,16)[:,None]>0,1.,-1.)
    A=H.copy()
    np.fill_diagonal(A,0)
    for it in range(20):
        old=s.copy()
        for j in rng.permutation(k):
            s[:,j]=np.where(s@A[j]<g[j],1.,-1.)
        if np.array_equal(old,s): break
    s=np.unique(s,axis=0)
    score=s@g-0.5*np.sum((s@H)*s,axis=1)
    w=np.exp(score-score.max())
    return w@s/w.sum()
