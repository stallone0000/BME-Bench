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


def records(x):
    return np.concatenate([x[:-1],x[1:]],axis=1)


def cycle(x):
    # Generate both signs of a screw displacement about the current axis.
    from scipy.spatial.transform import Rotation
    h = x.reshape(-1,4,13,3)
    arm = h-h.mean(2,keepdims=True)
    axis = np.einsum('tcij,i->tcj',arm,np.arange(-6,7))
    axis /= np.linalg.norm(axis,axis=2,keepdims=True)
    rot = Rotation.from_rotvec(.388*axis.reshape(-1,3)).as_matrix().reshape(-1,4,3,3)
    dist = 2.78*axis[:,:,None]
    return np.stack([arm@rot.swapaxes(-1,-2)-arm+dist,arm@rot-arm-dist],axis=1)


def state_prob(x,delta,y,sd,valid):
    # Bounded residual matched filter across the two independent
    # observations, then a short median filter on the selected state.
    from scipy.ndimage import median_filter
    n = len(y)
    def energy(r):
        u = (r*r).sum(-1,keepdims=True)/(sd**2+.10)
        return (valid*np.minimum(u,16)).reshape(n,2,4,13).sum(-1)
    res = y-records(x)
    zero = energy(res)
    odds = np.zeros((n+1,9))
    for k in range(2):
        diff = zero-energy(res-records(delta[:,k].reshape(x.shape)))
        odds[:-1,1+4*k:5+4*k] += diff[:,0]
        odds[1:,1+4*k:5+4*k] += diff[:,1]
    odds[:,0] = 13.
    states = np.eye(9)[odds.argmax(1)]
    smooth = median_filter(states,(3,1),mode="nearest")
    return smooth[:,1:].reshape(n+1,2,4,1,1)


def calibrate(raw,expected,center,w):
    # Moving least squares fit of the calibration along each detector axis.
    from scipy.ndimage import gaussian_filter1d
    def pool(a):
        return gaussian_filter1d(a.sum(1),2.1,axis=0)
    x = expected-center
    return 1+(pool(w*x*(raw-expected))/(pool(w*x*x)+40))[:,None].clip(-.22,.22)


def repair(ref,x):
    from scipy.spatial.distance import pdist
    for h in x:
        if pdist(h).min() < 3.0001:
            q = h.reshape(4,13,3)
            center = q.mean(1,keepdims=True)
            for scale in (.01,.03,.06,.12,.25):
                if pdist((q+scale*center).reshape(52,3)).min() > 3.0001:
                    q += scale*center
                    break
            else:
                h[:] = ref
    return x


def reconstruct(ref,bank,y0,yt,t,sigma,mask):
    n = len(t)
    if n < 5:
        return yt.copy()
    evaluate = atlas(ref,bank)
    z = np.zeros((n+1,3))
    raw = np.concatenate([y0,(yt-(1-t)*y0)/t],axis=1)
    sd = np.concatenate([np.full_like(y0[:,:,:1],np.sqrt(.5)),
                         np.ones_like(y0[:,:,:1])*sigma*np.sqrt((1-t)/t)],1)
    visible = np.tile(mask,(1,2))[...,None]
    R,d = pose(np.tile(ref,(n,2,1)),raw,visible/(sd**2+.7))
    gain = 1.
    prob = 0.
    for it in range(17):
        obs = (raw-d)/gain+d
        x,J = evaluate(z)
        if it in (2,5,9,14):
            prob = state_prob(x,cycle(x),(obs-d)@R.transpose(0,2,1),
                              np.sqrt(sd**2+.6*.52**it),visible)
        physical = x+(cycle(x)*prob).sum(1).reshape(x.shape)
        physical -= physical.mean(1,keepdims=True)
        model = records(physical)
        var = sd**2+.012+.8*.5**it
        err = obs-model@R-d
        # Estimate coherent offsets from robust within-chain means.
        view = (n,2,4,13,1)
        r = err.reshape(n,2,4,13,3)
        wt = visible/(var*(1+((err**2).sum(-1,keepdims=True)/var/23)**2))
        w = wt.reshape(view)
        total = w.sum((1,3),keepdims=True)
        bias = (r*w).sum((1,3),keepdims=True)/(.1+total)
        evidence = (bias*bias).sum(-1,keepdims=True)*total
        slip = 1/(1+((20+100*.50**it)/(evidence+1e-8))**3)
        offset = np.broadcast_to(bias*slip,r.shape).reshape(obs.shape)
        corrected = obs-offset
        err = corrected-model@R-d
        wt = visible/(var*(1+((err**2).sum(-1,keepdims=True)/var/18)**2))
        R,d = pose(model,corrected,wt)
        if it in (1,4,7,10,13,15):
            gain = calibrate(raw,model@R+d+offset,d,wt)
        residual = (corrected-d)@R.transpose(0,2,1)-model
        A = np.zeros((n+1,3,3))
        b = np.zeros((n+1,3))
        for side,sl in enumerate((slice(None,-1),slice(1,None))):
            wv = np.split(wt,2,axis=1)[side]
            dr = np.split(residual,2,axis=1)[side]
            jw = (J[sl].reshape(n,3,-1,3)*wv[:,None]).reshape(n,3,-1)
            A[sl] += jw@J[sl].transpose(0,2,1)
            b[sl] += (jw@dr.reshape(n,-1,1))[:,:,0]
        z = np.clip(track(A,b,z),-4.,4.)
    return repair(ref,rigid(ref,physical[1:]))@R+d
