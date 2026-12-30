from core import *
def run(fit,seed,steps,initial=None):
    x = fit.x
    dist, mass = clusters(fit,seed)
    a = expnorm(-dist/(np.sort(dist,axis=1)[:,20:21]+1e-8))
    if initial is not None:
        a,mass=initial
    for it in range(12):
        _,dy,_ = fit.eval(a@x,mass)
        candidates = dy@x.T
        # Include new exposed support and fully correct the active coefficients.
        active = np.argsort(-a,axis=1)[:,:22]
        new = np.argsort(candidates,axis=1)[:,:8]
        idx = np.column_stack([active,new])
        support=x[idx]
        start=np.sqrt(np.take_along_axis(a,idx,axis=1))
        start[:,22:] = .055
        def fun(z):
            p=z[:-L].reshape(K,-1)
            norm=(p*p).sum(1,keepdims=True)
            w=p*p/norm
            y=np.einsum('ij,ijk->ik',w,support)
            f,dy,dm=fit.eval(y,z[-L:]*2)
            dw=np.einsum('ik,ijk->ij',dy,support)-(dy*y).sum(1,keepdims=True)
            return f,np.r_[(2*p*dw/norm).ravel(),dm*2]
        res=minimize(fun,np.r_[start.ravel(),mass*.5],jac=True,method='L-BFGS-B',
                     options=dict(maxiter=steps//12,maxcor=16,ftol=1e-14,gtol=1e-10))
        a.fill(0)
        p=res.x[:-L].reshape(K,-1)**2
        np.add.at(a,(np.arange(K)[:,None],idx),p/p.sum(1,keepdims=True))
        mass=res.x[-L:]*2
    return a,mass
