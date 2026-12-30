def _register(atlas, observed):
    # Alternate exact quartet assignments and robust regression. With a
    # balanced reference, bundle means can be uninformative. Use a bank
    # of deterministic starts and compare the refits in observation space.
    b,n,k = atlas.shape
    A = atlas.reshape(b,-1,4,k)
    Z = observed.reshape(b,-1,4,5)
    U = A.sum(2)
    eye = np.eye(k)
    rng = np.random.default_rng(9147)
    starts = 32
    coef = np.broadcast_to(rng.standard_normal((starts,k,5)),(b,starts,k,5)).copy()
    coef[:,0] = np.linalg.solve(U.transpose(0,2,1)@U+.45*eye,
                                U.transpose(0,2,1)@Z.sum(2))
    target = observed[:,None]
    for step in range(24):
        pred = (atlas[:,None] @ coef).reshape(b,-1,n//4,4,5)
        sim = Z[:,None] @ pred.swapaxes(-1,-2)
        score = sum(sim[...,j,_PERM[:,j]] for j in range(4))
        idx = _PERM[score.argmax(axis=-1)]
        row = (idx+np.arange(0,n,4)[None,None,:,None]).reshape(b,-1,n)
        F = atlas[np.arange(b)[:,None,None],row]
        err = np.sum((F@coef-target)**2,-1)
        Ft = (F/(max(1.,8.-step)*1.+err[...,None])).swapaxes(-1,-2)
        coef = np.linalg.solve(Ft@F+.025*eye,Ft@target)
    cost = np.log1p(np.sum((F@coef-target)**2,-1)).sum(-1)
    sel = np.arange(b),cost.argmin(1)
    return idx[sel],F[sel],coef[sel]


