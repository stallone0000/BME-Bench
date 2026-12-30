def polish(fit,a,m):
    # Discrete local search near either endpoint of each chosen segment.
    # Include nearby sites at different depths and re-fit the continuous
    # variables after each change before comparing costs.
    fit.power = 3
    fit.eps = .00025
    fit.penalty = 2.
    fit.mult.fill(0.)
    rng = np.random.default_rng(1902)
    x = fit.x
    features = x.reshape(-1,4,8).mean(1)
    features[:,4:] *= .45
    idx = np.argsort(-a,axis=1)[:,:2]
    a,m = refine(fit,a,m,idx,320)
    for rep in range(1):
        for pos in rng.permutation(2*K):
            i,j = divmod(pos,2)
            f,grad,_ = fit.eval(a@x,m)
            old = idx[i,j]
            dist = ((features-features[old])**2).sum(1)
            dist[idx[i]]=np.inf
            near = np.argsort(dist)[:12]
            improvement = (x[old]-x[near])@grad[i]
            chosen = near[np.argmax(improvement/(dist[near]+.01))]
            nxt = idx.copy()
            nxt[i,j] = chosen
            b = a.copy()
            b[i,chosen],b[i,old] = b[i,old],0.
            b,n = refine(fit,b,m,nxt,105)
            if fit.eval(b@x,n)[0] < f:
                idx,a,m = nxt,b,n
    fit.power = 32
    return finish(fit,a,m)
