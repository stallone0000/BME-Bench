def design(fit):
    # Wide, fixed local + global candidate pools. Joint trajectory fit,
    # compress the best candidates to six tracks, then constrained refit.
    choices = []
    fit.penalty = .22
    fit.eps = .001
    for seed in range(5):
        dist, mass = clusters(fit,seed)
        rng = np.random.default_rng(seed+137)
        order = np.argsort(dist,axis=1)
        local = order[:,:48]
        global_idx = np.array([rng.choice(row[48:],min(48,len(row)-48),replace=False)
                               for row in order])
        idx = np.column_stack([local,global_idx])
        a = expnorm(-dist/(np.sort(dist,axis=1)[:,20:21]+1.e-8))
        a,mass = refine(fit,a,mass,idx,1250)
        a,mass = refine(fit,a,mass,np.argsort(-a,axis=1)[:,:6],450)
        choices.append((a,mass))
    fit.eps = 0.
    a,m = min(choices,key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
    ratio = fit.eval(a@fit.x,m,True)/[.006,.006,.004,.006,.0022]
    fit.w *= (ratio/ratio.mean())**1.5
    return finish(fit,a,m)


def calibrate(x, questions, gates, slots):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        fit = Fit(x.numpy().reshape(4,-1,8),questions.numpy(),gates.numpy())
        a,m = design(fit)
    return torch.from_numpy(np.tile(np.log(a+1.e-22),(1,4))),torch.from_numpy(m)
