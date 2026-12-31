    # BEGIN EXTENSION
    @staticmethod
    def encode(walk, gradients, dt):
        phase = gradients.reshape(len(gradients),-1) @ walk.reshape(-1,walk.shape[-1])
        return abs(np.exp((-267522187j*dt)*phase).mean(1))

    @staticmethod
    def reconstruct(y,b,x,sigma,spectra,properties):
        return invert(y,b,x,sigma,spectra)



def gain_fit(raw, signal, valid, x, noise, old=None):
    """Spatial robust locally linear calibration per shot with edge correction."""
    from scipy.ndimage import gaussian_filter1d
    def filt(z):
        return gaussian_filter1d(z, max(1,len(x)*.014),axis=0,mode='constant',truncate=3.)
    X = x[:,None,None]
    gain = np.ones_like(raw) if old is None else old
    for i in range(4):
        residual = raw-signal*gain
        w = valid*np.minimum(1,1.5*noise/np.maximum(abs(residual),1e-10))
        sw = w*signal**2
        sy = w*signal*(raw-signal)
        a,b,c = filt(sw),filt(X*sw),filt(X**2*sw)
        r,s = filt(sy),filt(X*sy)
        gain = 1 + ((c-X*b)*r+(X*a-b)*s)/np.maximum(a*c-b*b,1e-12)
        gain = gain.clip(.45,1.55)
    return gain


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
            g = gain_fit(raw,pred,valid,x,sigma,g)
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
