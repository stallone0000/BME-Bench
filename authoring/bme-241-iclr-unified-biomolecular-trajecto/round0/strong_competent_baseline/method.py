    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        estimate = reconstruct(ref, bank, y0, yt, t, sigma, mask)
        den = self.expectation_on_den(yt, y0, estimate, t, sigma)
        return estimate-y0, den


INTERP_MATCHER = StochasticInterpolantMatcher()


def pose(x,y,w):
    w = w / w.sum(1,keepdims=True)
    c = (x*w).sum(1,keepdims=True)
    d = (y*w).sum(1,keepdims=True)
    u,_,v = np.linalg.svd(((x-c)*w).transpose(0,2,1)@(y-d))
    u[:,:,2] *= np.linalg.det(u@v)[:,None]
    R = u@v
    return R,d-c@R


def rigid(ref,x):
    h = ref.reshape(4,-1,3)
    p = x.reshape(len(x),4,-1,3)
    c = h.mean(1,keepdims=True)
    d = p.mean(2,keepdims=True)
    u,_,v = np.linalg.svd((h-c).transpose(0,2,1)@(p-d))
    u[...,2] *= np.linalg.det(u@v)[...,None]
    return ((h-c)@u@v+d).reshape(x.shape)


def track(A,b,z):
    from scipy.linalg import solveh_banded
    n = len(z)
    # Quadratic temporal penalty on velocity and acceleration
    band = np.zeros((7,n*3))
    rhs = (A@z[...,None])[...,0]+b
    for i in range(3):
        for j in range(i+1):
            band[i-j,j::3] = A[:,i,j]
    band[0] += 0.34
    for k,coef in [(21.,[1,-1]),(107.,[1,-2,1])]:
        size = 3*(n-len(coef)+1)
        for i,u in enumerate(coef):
            for j,v in enumerate(coef[:i+1]):
                band[3*(i-j),3*j:3*j+size] += k*u*v
    return solveh_banded(band,rhs.ravel(),lower=True).reshape(z.shape)


def reconstruct(ref,bank,y0,yt,t,sigma,mask):
    # Joint generalized Procrustes + weighted PCA scores with a
    # constant-velocity smoothing prior. Rigidify at output.
    n = len(t)
    obs = np.concatenate([y0,(yt-(1-t)*y0)/t],axis=1)
    var = np.concatenate([np.full_like(y0[:,:,:1],.5),
                          np.ones_like(y0[:,:,:1])*sigma**2*(1-t)/t],1)+.01
    visible = np.tile(mask,(1,2))[...,None]
    center = bank.mean(0)
    X = (bank-center).reshape(len(bank),-1)
    lam,V = np.linalg.eigh(X.T@X/len(bank))
    basis = (V[:,-3:]*np.sqrt(lam[-3:])).T
    z = np.zeros((n+1,3))
    R,d = pose(np.tile(ref,(n,2,1)),obs,visible/(var+.65))
    for it in range(15):
        x = center+(z@basis).reshape(n+1,-1,3)
        model = np.concatenate([x[:-1],x[1:]],axis=1)
        scale = var+.55*.4**it
        r2 = ((obs-model@R-d)**2).sum(-1,keepdims=True)/scale
        # Redescending IRLS, with annealing for initial misregistration
        w = visible/(scale*(1+(r2/17)**2))
        R,d = pose(model,obs,w)
        obs0 = (obs-d)@R.transpose(0,2,1)
        A = np.zeros((n+1,3,3))
        b = np.zeros((n+1,3))
        for sl,res,weight in zip([slice(None,-1),slice(1,None)],
                                 np.split(obs0-model,2,axis=1),np.split(w,2,axis=1)):
            B = (basis.reshape(3,-1,3)*weight[:,None]).reshape(n,3,-1)
            A[sl] += B@basis.T
            b[sl] += (B@res.reshape(n,-1,1))[:,:,0]
        z = track(A,b,z)
    x = center+(z[1:]@basis).reshape(n,-1,3)
    return rigid(ref,x)@R+d
