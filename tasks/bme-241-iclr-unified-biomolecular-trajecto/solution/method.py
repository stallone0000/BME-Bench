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
    # Compare coherent screw states, profiling an optional nuisance
    # translation per helix so that a readout slip need not imply motion.
    n = len(y)
    view = (n,2,4,13,1)
    var = sd.reshape(view)**2+.045
    keep = valid.reshape(view)
    res = (y-records(x)).reshape(n,2,4,13,3)
    def cost(r):
        u = (r*r).sum(-1,keepdims=True)/var
        wt = keep/(1+(u/30)**2)/var
        shift = (r*wt).sum(3,keepdims=True)/(.05+wt.sum(3,keepdims=True))
        adjusted = r-shift
        v = (adjusted**2).sum(-1,keepdims=True)/var
        return np.minimum((keep*np.minimum(u,21)).sum((3,4)),
                          (keep*np.minimum(v,21)).sum((3,4))+12)
    zero = cost(res)
    odds = np.zeros((n+1,9))
    for k in range(2):
        diff = (zero-cost(res-records(delta[:,k]).reshape(res.shape))).clip(-60,60)
        odds[:-1,1+4*k:5+4*k] += diff[:,0]
        odds[1:,1+4*k:5+4*k] += diff[:,1]
    # A persistent single active chain can enter or leave the resting basin.
    trans = np.eye(9)*.84
    trans[0,1:] = .02
    trans[1:,0] = .16
    emit = np.exp(.36*(odds-odds.max(1,keepdims=True)))
    post = emit.copy()
    for p in (post,post[::-1]):
        alpha = trans[0].copy()
        for i in range(len(p)):
            p[i] *= alpha
            alpha = (alpha*emit[i if p.strides[0]>0 else n-i]) @ trans
            alpha /= alpha.sum()
    return (post/post.sum(1,keepdims=True))[:,1:].reshape(n+1,2,4,1,1)


def calibrate(raw,expected,center,w):
    # Piecewise least-squares gain in detector axes, shared across
    # chains and observations. Penalize adding a calibration boundary.
    n = len(w)
    x = expected-center
    a = (w*x*x).sum(1)
    b = (w*x*(raw-expected)).sum(1)
    stats = np.vstack([np.zeros(6),np.cumsum(np.c_[a,b],axis=0)])
    i,j = np.triu_indices(n+1,4)
    diff = stats[j]-stats[i]
    cost = np.full((n+1,n+1),np.inf)
    cost[i,j] = 33-(diff[:,3:]**2/(diff[:,:3]+130)).sum(1)
    prev = np.zeros(n+1,int)
    best = np.full(n+1,np.inf)
    best[0] = 0.
    for j in range(4,n+1):
        v = cost[:j,j]+best[:j]
        prev[j] = v.argmin()
        best[j] = v[prev[j]]
    j = n
    gain = np.zeros_like(a)
    while j:
        i = prev[j]
        block = stats[j]-stats[i]
        gain[i:j] = block[3:]/(block[:3]+130)
        j = i
    return 1+gain[:,None].clip(-.22,.22)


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


def consensus(model,y,visible,var,R,d):
    # Fit pose using internal vectors of every helix, and a consensus
    # subset of their centroids. Compare with a penalized slip likelihood.
    n = len(model)
    shape = (n,2,4,13,1)
    vec = shape[:-1]+(3,)
    y = y.reshape(vec)
    model = model.reshape(vec)
    var = var.reshape(shape)
    visible = visible.reshape(shape)
    def pool(a):
        return a.sum((1,3),keepdims=True)
    def mean(x,w):
        return pool(x*w)/np.maximum(pool(w),1e-9)
    err = y-model@R[:,None,None]-d[:,None,None]
    w = visible/var
    for _ in range(3):
        e = err-mean(err,w)
        w = visible/(var*(1+((e*e).sum(-1,keepdims=True)/var/19)**2))
    ym = mean(y,w)
    xm = mean(model,w)
    best = np.full(n,np.inf)
    for k in range(-1,4):
        use = np.arange(4)[None,None,:,None,None]!=k
        mw = pool(w)*use
        mass = np.maximum(mw.sum(2,keepdims=True),1.e-7)
        xc = (mw*xm).sum(2,keepdims=True)/mass
        yc = (mw*ym).sum(2,keepdims=True)/mass
        X = model-np.where(use,xc,xm)
        Y = y-np.where(use,yc,ym)
        U,_,V = np.linalg.svd((w*X).reshape(n,-1,3).transpose(0,2,1)@Y.reshape(n,-1,3))
        U[:,:,2] *= np.linalg.det(U@V)[:,None]
        rot = U@V
        shift = (yc-xc@rot[:,None,None]).reshape(n,1,3)
        r = y-model@rot[:,None,None]-shift[:,None,None]
        within = r-mean(r,w)
        cost = pool(w*np.sum(within**2,-1,keepdims=True))
        cost += np.minimum(19,pool(w)*(mean(r,w)**2).sum(-1,keepdims=True))
        loss = cost.reshape(n,4).sum(1)
        update = loss<best
        R[update],d[update] = rot[update],shift[update]
        best[update] = loss[update]
    return R,d


def reconstruct(ref,bank,y0,yt,t,sigma,mask):
    n = len(t)
    if not np.any(bank-bank[:1]):
        rotation, center = pose(np.broadcast_to(ref, yt.shape),yt,mask[..., None])
        return ref@rotation+center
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
        if it in (3,7,12,16):
            R,d = consensus(model,obs,visible,var,R,d)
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
