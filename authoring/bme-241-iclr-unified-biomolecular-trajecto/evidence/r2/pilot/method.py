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


def identify(x,delta,y,sd,visible):
    """Profile switch boundaries with shared readout bias and centered motion."""
    n = len(y)
    shape = (n,2,4,13,1)
    var = sd.reshape(shape)**2+.035
    valid = visible.reshape(shape)
    r = (y-records(x)).reshape(n,2,4,13,3)
    w = valid/var
    for _ in range(3):
        mu = (w*r).sum(3,keepdims=True)/(w.sum(3,keepdims=True)+1e-8)
        w = valid/var/(1+(((r-mu)**2).sum(-1,keepdims=True)/var/18)**2)
    # Dwell evidence includes local spin. Bound its influence because a
    # coherent registration error can also explain a full run of observations.
    basis = np.eye(4)
    pair = (basis[:,None]-basis[None])[~np.eye(4,dtype=bool)]
    states = np.concatenate([np.zeros((1,4)),basis,-basis,pair])
    shifts = np.einsum('isc,ticjd->tscjd', np.stack([states>0,states<0]).astype(float),delta)
    cent = shifts.mean(3)
    cent -= cent.mean(2,keepdims=True)
    margin = np.zeros((n+1,len(states)))
    for i,sl in enumerate([slice(None,-1),slice(1,None)]):
        for sign in range(2):
            h = delta[sl,sign]
            gain = (w[:,i]*h*(2*r[:,i]-h)).sum((2,3))
            margin[sl] += np.clip(gain,-20,14) @ ((states if sign==0 else -states)>0).T
    # Independent point errors yield a variance for the within-record contrast.
    prec = w.sum(3)
    wt = 1/(1/(prec[:,0]+1.e-8)+1/(prec[:,1]+1.e-8)+.018)
    diff = mu[:,1,:,0]-mu[:,0,:,0]
    def dist(direction):
        sq = ((diff[:,None]-direction)**2).sum(-1)
        return np.minimum(sq*wt.transpose(0,2,1),90).sum(-1)
    stay = dist(cent[1:]-cent[:-1])
    enter = dist(cent[1:])
    leave = dist(-cent[:-1])
    # An active state returns to rest before a new response.
    cost = np.full_like(margin,1e9)
    cost[0,0] = 0.
    back = np.zeros_like(cost,int)
    idx = np.arange(len(states))
    for k in range(n):
        idle = cost[k]+stay[k]
        begin = cost[k,0]+enter[k]+11
        end = cost[k]+leave[k]+11
        end[0] = idle[0]
        cost[k+1] = np.minimum(idle,begin)+.85-.085*margin[k+1]
        back[k+1] = np.where(idle<=begin,idx,0)
        last = end.argmin()
        back[k+1,0] = last
        cost[k+1,0] = end[last]
    state = np.zeros(n+1,int)
    for k in range(n,0,-1):
        state[k-1] = back[k,state[k]]
    return states[state]


def response(x,delta,states,y,sd,visible):
    # Estimate a separate amplitude per activated helix per dwell.
    n = len(y)
    shape = (n,2,4,13,1)
    pred = delta[:,0]*(states>0)[...,None,None]+delta[:,1]*(states<0)[...,None,None]
    shift = pred.reshape(n+1,52,3)
    shift -= shift.mean(1,keepdims=True)
    err = y-records(x+shift)
    var = sd**2+.045
    wt = visible/var/(1+(((err**2).sum(-1,keepdims=True)/var/14)**2))
    z = records(shift).reshape(n,2,4,13,3)
    a = np.zeros_like(states)
    b = np.zeros_like(states)
    for side,sl in enumerate((slice(None,-1),slice(1,None))):
        h = wt.reshape(shape)[:,side]
        a[sl] += (h*z[:,side]**2).sum((2,3))
        b[sl] += (h*z[:,side]*err.reshape(z.shape)[:,side]).sum((2,3))
    # Reconstruct the actual uncentered displacement before scaling.
    pred = delta[:,0]*(states>0)[...,None,None]+delta[:,1]*(states<0)[...,None,None]
    for c in range(4):
        bounds = np.r_[0,1+np.flatnonzero(np.diff(states[:,c])),n+1]
        for i,j in zip(bounds,bounds[1:]):
            if states[i,c]:
                adj = b[i:j,c].sum()/(65+a[i:j,c].sum())
                pred[i:j,c] *= 1+np.clip(adj,-.21,.21)
    return pred.reshape(x.shape)


def partition(features, penalty):
    """Segment noisy local affine coefficients with a cost per jump."""
    n = len(features)
    sums = np.vstack([np.zeros(features.shape[1]), features.cumsum(0)])
    i,j = np.triu_indices(n+1,8)
    score = np.full((n+1,n+1),np.inf)
    score[j,i] = penalty - ((sums[j]-sums[i])**2).sum(1)/(j-i)
    total = np.full(n+1,np.inf)
    total[0] = 0.
    back = np.zeros(n+1,int)
    for end in range(8,n+1):
        cost = total+score[end]
        back[end] = cost.argmin()
        total[end] = cost[back[end]]
    ends = [n]
    while ends[-1]:
        ends.append(back[ends[-1]])
    return np.array(ends[::-1])


def pool(x,edges):
    return np.repeat(np.add.reduceat(x,edges[:-1],axis=0),np.diff(edges),axis=0)


def relative(x,y,valid,edges=None,init=None):
    # Normalize the intercept to the scale of a detector coordinate.
    X = np.concatenate([x,np.full_like(x[:,:,:1],6)],2)
    w = valid
    eye = np.eye(4,3)
    for i in range(4 if edges is None else 2):
        if init is not None:
            r2 = ((y-X@init)**2).sum(-1,keepdims=True)
            w = valid/(1+(r2/(3.2 if edges is None else 1.9))**2)
        h = X.transpose(0,2,1)*w.transpose(0,2,1)
        lhs,rhs = h@X,h@y
        if edges is not None:
            lhs,rhs = pool(lhs,edges),pool(rhs,edges)
        init = np.linalg.solve(lhs+8*np.eye(4),rhs+8*eye)
    return init


def stretch(model,measured,wt,edges=None):
    m = model.transpose(0,2,1)*wt.transpose(0,2,1)
    h,y = m@model, m@measured
    if edges is not None:
        h,y = pool(h,edges),pool(y,edges)
    g = np.linalg.solve(h+20*np.eye(3),y+20*np.eye(3))
    l,q = np.linalg.eigh(.5*(g+g.transpose(0,2,1)))
    return (q*l.clip(.8,1.2)[:,None])@q.transpose(0,2,1)


def initialize(ref,y0,yt,valid):
    d = (y0*valid).sum(1,keepdims=True)/valid.sum(1,keepdims=True)
    M = relative(y0-d,yt-d,valid)
    edges = partition(M.reshape(len(d),-1),.10)
    M = relative(y0-d,yt-d,valid,edges,M)
    # Allow missing subunits when locating the optical center.
    X = np.broadcast_to(ref,y0.shape)
    w = valid
    for _ in range(4):
        R,d = pose(X,y0,w)
        w = valid/(1+(((y0-X@R-d)**2).sum(-1,keepdims=True)/24)**2)
    M = relative(y0-d,yt-d,valid,edges,M)
    single = stretch(X@R,y0-d,w)
    blocks = partition(single.reshape(len(d),-1),.063)
    return R,d,edges,M,blocks,stretch(X@R,y0-d,w,blocks)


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

    sd = np.concatenate([np.full_like(y0[:,:,:1],np.sqrt(.5)),
                         np.ones_like(y0[:,:,:1])*sigma*np.sqrt((1-t)/t)],1)
    visible = np.tile(mask,(1,2))[...,None]
    valid = mask[...,None]
    R,d,edges,M,blocks,H = initialize(ref,y0,yt,valid)
    states = np.zeros((n+1,4))
    for it in range(18):
        first = (y0-d)@np.linalg.inv(H)+d
        intermediate = (yt-d-6*M[:,3:])@np.linalg.inv(H@M[:,:3])+d
        obs = np.concatenate([first,(intermediate-(1-t)*first)/t],axis=1)
        x,J = evaluate(z)
        aligned = (obs-d)@R.transpose(0,2,1)
        cycle_delta = cycle(x)
        if it in (1,4,8,13):
            states = identify(x,cycle_delta,aligned,sd,visible)
        physical = x+response(x,cycle_delta,states,aligned,sd,visible)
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
        if it in (0,1,3,5,8,11,14,16):
            target = model@R+offset
            obs_t = (yt-d-6*M[:,3:])@np.linalg.inv(M[:,:3])
            measured = np.concatenate([y0-d,(obs_t-(1-t)*(y0-d))/t],axis=1)
            if it in (1,5):
                local = stretch(target,measured,wt)
                blocks = partition(local.reshape(n,-1),.051)
            H = stretch(target,measured,wt,blocks)
            design = (1-t)*(y0-d)+t*(target[:,52:]@H)
            M = relative(design,yt-d,valid,edges,M)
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
