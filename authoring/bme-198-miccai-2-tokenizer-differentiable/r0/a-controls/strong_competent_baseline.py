from core import *
def run(fit, seed, steps):
    x = fit.x
    dist, mass = clusters(fit, seed)
    # Local soft assignments plus scatter support from across the entire slab.
    idx = np.argsort(dist,axis=1)[:,:72]
    idx = np.column_stack([idx,np.random.default_rng(seed).choice(len(x),(K,48))])
    support = x[idx]
    d = np.take_along_axis(dist,idx,axis=1)
    start = -np.minimum(d/(d[:,20:21]+1e-8),5)
    def fun(z):
        w = expnorm(z[:-L].reshape(K,-1))
        y = np.einsum('ij,ijk->ik',w,support)
        f,dy,dm = fit.eval(y, z[-L:]*.25)
        dw = np.einsum('ik,ijk->ij',dy,support) - (dy*y).sum(1,keepdims=True)
        return f,np.r_[(w*dw).ravel(),dm*.25]
    res = minimize(fun,np.r_[start.ravel(),mass*4],jac=True,method='L-BFGS-B',
                   options=dict(maxiter=steps,maxcor=16,ftol=1e-13,gtol=1e-10))
    a = np.zeros((K,len(x)))
    np.add.at(a,(np.arange(K)[:,None],idx),expnorm(res.x[:-L].reshape(K,-1)))
    return a,res.x[-L:]*.25


def design(fit):
    options = [run(fit,seed,1440) for seed in range(3)]
    return min(options,key=lambda t:fit.eval(t[0]@fit.x,t[1])[0])
