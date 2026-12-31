import numpy as np
class pipenet:
    # BEGIN EXTENSION
    @staticmethod
    def encode(walk, gradients, dt):
        phase = gradients.reshape(len(gradients),-1) @ walk.reshape(-1,walk.shape[-1])
        return abs(np.exp((-267522187j*dt)*phase).mean(1))

    @staticmethod
    def reconstruct(y,b,x,sigma,spectra,properties):
        return invert(y,b,x,sigma,spectra)


def gain_fit(raw, signal, valid, x, noise):
    """Profile a rectangular motion event against the affine receiver field."""
    from scipy.ndimage import median_filter, uniform_filter1d

    v = len(x)
    X = x[:, None, None]
    rows = np.arange(v+1)[:, None, None]
    z = raw - signal

    # A local reference rejects isolated impulses without treating a large
    # coherent offset as thermal noise. Impute gaps only for this pilot.
    def local(a):
        return uniform_filter1d(a, 7, axis=0, mode="reflect")

    ratio = z / np.maximum(signal, 1e-8)
    pilot = np.where(valid, ratio, local(valid*ratio)/local(valid.astype(float)).clip(1e-8))
    pilot = median_filter(pilot, size=(7, 1, 1))
    weights = valid * np.minimum(1., 4*noise / np.maximum(abs(z-signal*pilot), 1e-12))**2
    box = np.zeros_like(raw)

    def prefix(a):
        return np.concatenate((np.zeros_like(a[:1]), np.cumsum(a, axis=0)))

    for iteration in range(4):
        sw = weights * signal**2
        sy = weights * signal * z
        a = sw.sum(0) + 1e-10
        b = (sw*X).sum(0)
        c = (sw*X*X).sum(0) + 1e-10
        det = a*c - b*b

        def affine(u, h):
            return (c*u-b*h)/det, (a*h-b*u)/det

        g0, g1 = affine(sy.sum(0), (sy*X).sum(0))
        if iteration == 0:
            # Eliminate both affine coefficients from the normal equations.
            # Prefix sums give the exact weighted improvement for each
            # interval on a coarse mesh, including intervals at either end.
            mesh = np.unique(np.r_[np.arange(0, v, max(1, v//64)), v])
            mass, moment, contrast = [prefix(s)[mesh] for s in
                                     (sw, sw*X, sy-sw*(g0+X*g1))]
            best = np.zeros_like(a)
            left = right = np.zeros_like(a, dtype=int)
            for width in range(1, len(mesh)-1):
                j, k, r = (p[width:]-p[:-width] for p in (mass, moment, contrast))
                h0, h1 = affine(j, k)
                support = j-j*h0-k*h1
                improvement = r*r / support.clip(1e-10)
                index = improvement.argmax(0)
                value = np.take_along_axis(improvement, index[None], 0)[0]
                better = value > best*(1+1e-8)
                left = np.where(better, mesh[index], left)
                right = np.where(better, mesh[index+width], right)
                best = np.maximum(best, value)
            box = (rows[:-1] >= left) & (rows[:-1] < right)

        j = (sw*box).sum(0)
        k = (sw*box*X).sum(0)
        h0, h1 = affine(j, k)
        support = (j-j*h0-k*h1).clip(1e-10)
        contrast = (sy*box).sum(0)-j*g0-k*g1
        amp = np.where(abs(contrast) > 4.8*noise*np.sqrt(support), contrast/support, 0.)
        intercept, slope = g0-h0*amp, g1-h1*amp
        if iteration >= 2:
            intercept -= intercept.mean(0)
            slope -= slope.mean(0)
        base = intercept + X*slope
        residual = z-signal*base
        shift = signal*amp
        if iteration < 2:
            # Refine each edge at voxel resolution. The likelihood ratio
            # uses signal units on both sides and bounded influence for spikes.
            cap = (5*noise + .6*abs(shift))**2

            def loss(error):
                return np.minimum(error**2, cap)

            cost = prefix(valid*(loss(residual)-loss(residual-shift)))
            mid = (left+right)//2
            lo = np.where(rows <= mid, cost, np.inf)
            hi = np.where(rows > mid, cost, -np.inf)
            # Center ties in unobserved gaps.
            left = (lo.argmin(0)+v-lo[::-1].argmin(0))//2
            right = (hi.argmax(0)+v-hi[::-1].argmax(0))//2
            box = (rows[:-1] >= left) & (rows[:-1] < right)
        err = residual - shift*box
        weights = valid * np.minimum(1., 2.5*noise/np.maximum(abs(err), 1e-12))**2
    return (1+base+amp*box).clip(.45, 1.55)


def init_tissue(raw, gain, b, mask, sigma):
    sel = b>100
    y,g,ok = raw[:,:,sel],gain[:,:,sel],mask[:,:,sel]
    a = b[sel]/1000.
    f = np.full((len(y),1,1),.18)
    d = np.ones_like(f)*1.2
    for i in range(7):
        e = g*np.exp(-d*a)
        r = (1-f)*e-y
        w = ok*np.minimum(1,(max(2,8-2*i)*sigma)/np.maximum(abs(r),1e-10))
        df,dd = increment(e,(1-f)*e*a,r,w)
        f = (f+df).clip(0., .5)
        d = (d+dd).clip(.2, 3.)
    return f,d


def increment(a,b,r,w):
    def pool(z):
        return (z*w).sum((1,2),keepdims=True)
    aa,ab,bb = pool(a*a)+.0001,pool(a*b),pool(b*b)+.0001
    ar,br = pool(a*r),pool(b*r)
    den = aa*bb-ab**2
    return (ar*bb-ab*br)/den,(br*aa-ab*ar)/den


def search(target,weight,model):
    """Conditional profile over all adjacent flow pairs and a shared substrate."""
    v,t,m = target.shape
    n,k,_ = model.shape
    def cross(a,h):
        return (a.reshape(v*t,m) @ h.reshape(-1,m).T).reshape(v,t,n,-1)
    dot = cross(weight*target,model)
    square = cross(weight,model**2)
    dist = square-2*dot
    norm = cross(weight,np.diff(model,axis=1)**2).clip(1e-12)
    numer = .5*(dist[:,:,:,:-1]-dist[:,:,:,1:]+norm)
    alpha = (numer/norm).clip(0,1)
    loss = dist[:,:,:,:-1]+alpha*(alpha*norm-2*numer)
    net = loss.min(-1).sum(1).argmin(-1)
    rows = np.arange(v)[:,None],np.arange(t),net[:,None]
    lo = loss[rows].argmin(-1)
    frac = alpha[rows+(lo,)]
    W = np.zeros((v,t,n,k))
    W[rows+(lo,)] = 1-frac
    W[rows+(lo+1,)] = frac
    return W


def invert(y,b,x,sigma,spectra):
    v,t,m = y.shape
    valid = np.isfinite(y)
    raw = np.nan_to_num(y)
    low = (b>0)&(b<=100)
    model = np.zeros((*spectra.shape[:2],m))
    model[:,:,low] = spectra[:,:,:low.sum()]
    model[:,:,b==0] = 1.
    center = np.nanmedian(np.where(valid.any(1,keepdims=True),y,.8),axis=1,keepdims=True)
    center = np.broadcast_to(np.nan_to_num(center,nan=.8),y.shape)
    g = gain_fit(raw,center,valid,x,sigma*1.8)
    f,d = init_tissue(raw,g,b,valid,sigma)
    scale = b/1000
    residual = raw-g*center
    for it in range(8):
        tissue = np.exp(-scale*d)
        r = abs(residual)/sigma
        if it<2:
            robust = np.minimum(1,3.0/np.maximum(r,1e-9))
        else:
            robust = 1/(1+.008*np.exp(np.minimum(.47*r*r,22)))
        weights = robust*valid
        target = (raw/g-(1-f)*tissue)/np.maximum(f, 1e-8)
        w = search(target[:,:,low],(g*g*weights)[:,:,low],model[:,:,low])
        vascular = w.reshape(v,t,-1) @ model.reshape(-1,m)
        pred = (1-f)*tissue+f*vascular
        if it in (0,3,7):
            g = gain_fit(raw,pred,valid,x,sigma)
        df,dd = increment(g*(tissue-vascular),g*(1-f)*scale*tissue,g*pred-raw,weights)
        f = (f+df).clip(0., .5)
        d = (d+dd).clip(.2, 3.)
        residual = raw-g*((1-f)*np.exp(-scale*d)+f*vascular)
    target = (raw/g-(1-f)*np.exp(-scale*d))/np.maximum(f, 1e-8)
    w = refine_cycle(w,target[:,:,low],(weights*g*g*f*f)[:,:,low],model[:,:,low],sigma)
    return f.ravel(),d.ravel(),w,g


def refine_cycle(w, data, weight, model, sigma):
    """Condition each flow on a periodic trend fitted to the other cardiac bins."""
    v,t,n,k = w.shape
    substrate = w[:,0].sum(-1).argmax(-1)
    grid = np.linspace(0,k-1,(k-1)*8+1)
    lo = np.minimum(grid.astype(int),k-2)
    frac = (grid-lo)[:,None]
    table = model[:,lo]*(1-frac)+model[:,lo+1]*frac
    # Within the selected anatomy, integrate the local flow likelihood.
    score = np.empty((v,t,len(grid)))
    for i in range(n):
        rows = substrate==i
        h = table[i].T
        score[rows] = (weight[rows]*data[rows])@h - .5*(weight[rows]@(h*h))
    score /= sigma**2
    def posterior(s):
        prob = np.exp(s-s.max(-1,keepdims=True))
        return prob/prob.sum(-1,keepdims=True)
    p = posterior(score)
    mean = p@grid
    variance = (p@(grid*grid)-mean*mean).clip(.002,4)
    theta = np.arange(t)*2*np.pi/t
    basis = np.array([np.ones(t),np.sin(theta),np.cos(theta),np.sin(2*theta),np.cos(2*theta)]).T
    amp = mean.mean(1).clip(1)
    precision = 1/(variance+.015)
    prior = np.column_stack([np.zeros(v),1/(.2*amp)**2,1/(.2*amp)**2,
                             1/(.036*amp)**2,1/(.036*amp)**2])
    normal = basis.T@(precision[:,:,None]*basis)+np.eye(5)*prior[:,None,:]
    smoother = (basis@np.linalg.inv(normal)@basis.T)*precision[:,None,:]
    lev = np.diagonal(smoother,axis1=1,axis2=2).clip(0,.995)
    pred = (np.einsum('vij,vj->vi',smoother,mean)-lev*mean)/(1-lev)
    uncertainty = .018+lev/(1-lev)/precision
    adj = posterior(score-.5*(grid-pred[:,:,None])**2/uncertainty[:,:,None])
    # Median in knot units reduces sensitivity to distant, weakly identified modes.
    mid = (adj.cumsum(-1)<.5).sum(-1)
    q = (.65*(adj@grid)+.35*grid[mid]).clip(0,k-1)
    j = np.minimum(q.astype(int),k-2)
    ix = np.arange(v)[:,None],np.arange(t),substrate[:,None]
    weights = np.zeros_like(w)
    weights[ix+(j,)] = 1-(q-j)
    weights[ix+(j+1,)] = q-j
    return weights
