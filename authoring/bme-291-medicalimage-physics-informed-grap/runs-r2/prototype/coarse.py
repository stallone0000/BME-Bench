def initialize_low(d,field,slab,gain,sigma,channel,theta):
    """Search separate wrap basins for each slab on a common field."""
    from itertools import product
    freq,fold,valid,obs,rot,index = channel
    K = len(field)
    k = np.arange(K)[:,None]
    candidates = np.array(list(product([-.17,.17],[-.095,.095],[-.095,.095])))
    matrices = d.axes@rotation(*candidates[:,1:].T)[0]
    scores = []
    for (dt,_,_),A in zip(candidates,matrices):
        phase = (field@A.T)*(freq*(1+dt))
        src = 1+gain[...,None]*(np.exp(1j*phase)-1)
        err = obs-.76*src-.24*rot*src[k,fold]
        chi = (abs(err)**2).sum(2)/(sigma**2+.19**2)
        scores.append(np.bincount(slab,(valid*np.log1p(chi/9)).sum(1)))
    best = np.argmin(scores,axis=0)
    theta[index[:,:3]] = candidates[best[slab]]


