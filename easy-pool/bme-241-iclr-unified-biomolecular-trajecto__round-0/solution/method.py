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


def atlas(ref,bank):
    # Local chart from the structural ensemble, with curvature correction
    B = (bank-ref).reshape(len(bank),-1)
    _,U = np.linalg.eigh(B.T@B)
    z = B@U[:,-3:]
    z /= np.maximum(z.std(0),1e-8)
    def lift(a):
        return np.column_stack([np.ones(len(a)),a,(a[:,:,None]*a[:,None,:]).reshape(len(a),9)])
    C = np.linalg.lstsq(lift(z),B,rcond=1e-7)[0]
    H = C[4:].reshape(3,3,-1)
    def evaluate(a):
        J = C[1:4] + 2*(a[:,None,:]@H.reshape(3,-1)).reshape(len(a),3,-1)
        return ref+(lift(a)@C).reshape(len(a),-1,3), J
    return evaluate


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
    n = len(t)
    evaluate = atlas(ref,bank)
    z = np.zeros((n+1,3))
    obs = np.concatenate([y0,(yt-(1-t)*y0)/t],axis=1)
    sd = np.concatenate([np.full_like(y0[:,:,:1],np.sqrt(.5)),
                         np.ones_like(y0[:,:,:1])*sigma*np.sqrt((1-t)/t)],1)
    visible = np.tile(mask,(1,2))[...,None]
    # Rough frame alignment
    R,d = pose(np.tile(ref,(n,2,1)),obs,visible/(sd**2+.7))
    for it in range(13):
        x,J = evaluate(z)
        model = np.concatenate([x[:-1],x[1:]],1)
        if it == 4:
            R,d = consensus(model,obs,visible,sd**2+.02,R,d)
        err2 = ((obs-model@R-d)**2).sum(-1,keepdims=True)
        var = sd**2 + .007 + .55*(.36**it)
        u = err2/var
        wt = visible/(1+(u/19)**2)
        # Cap a whole helix's influence under coherent displacement.
        residual = (obs-model@R-d).reshape(n,2,4,-1,3)
        w = wt.reshape(n,2,4,-1,1)
        v = var.reshape(w.shape)
        bias = (residual*w/v).sum((1,3))
        evidence = (bias**2).sum(-1)/(.1+(w/v).sum((1,3))[:,:,0])
        factor = 1/(1+(evidence/(23+150*.45**it))**3)
        factor[evidence<evidence.max(1,keepdims=True)] = 1.
        wt = (w*factor[:,None,:,None,None]).reshape(wt.shape)/var
        R,d = pose(model,obs,wt)
        residual = (obs-d)@R.transpose(0,2,1)-model
        A = np.zeros((n+1,3,3))
        b = np.zeros((n+1,3))
        for side,sl in enumerate((slice(None,-1),slice(1,None))):
            wv = np.split(wt,2,axis=1)[side]
            delta = np.split(residual,2,axis=1)[side]
            jw = (J[sl].reshape(n,3,-1,3)*wv[:,None]).reshape(n,3,-1)
            A[sl] += jw@J[sl].transpose(0,2,1)
            b[sl] += (jw@delta.reshape(n,-1,1))[:,:,0]
        z = np.clip(track(A,b,z),-4.,4.)
    x,_ = evaluate(z)
    return rigid(ref,x[1:])@R+d


def consensus(model,obs,visible,var,R,d):
    # A displaced segment can drag the fit into a competing rigid pose.
    n = len(obs)
    best = np.full(n,np.inf)
    original = R.copy(),d.copy()
    for j in range(-1,4):
        keep = (np.arange(obs.shape[1])//13)%4 != j
        rotation,offset = original
        for step in range(4):
            u = ((obs-model@rotation-offset)**2).sum(-1,keepdims=True)/var
            weights = keep[None,:,None]*visible/(var*(1+(u/18)**2))
            rotation,offset = pose(model,obs,weights)
        u = ((obs-model@rotation-offset)**2).sum(-1,keepdims=True)/var
        residual = (obs-model@rotation-offset).reshape(n,2,4,-1,3)
        w = (visible/(var*(1+(u/18)**2))).reshape(n,2,4,-1,1)
        bias = (residual*w).sum((1,3))/(.2+w.sum((1,3)))
        loss0 = (np.minimum(u,20)*visible).reshape(n,2,4,-1).sum((1,3))
        adjusted = (residual-bias[:,None,:,None,:]).reshape(obs.shape)
        loss1 = (np.minimum((adjusted**2).sum(-1,keepdims=True)/var,20)*visible)
        loss1 = loss1.reshape(n,2,4,-1).sum((1,3))+23
        cost = loss0.sum(-1)-np.maximum(0,(loss0-loss1).max(-1))
        better = cost<best
        best[better] = cost[better]
        R[better],d[better] = rotation[better],offset[better]
    return R,d
