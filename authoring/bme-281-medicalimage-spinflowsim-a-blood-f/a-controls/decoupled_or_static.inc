    # BEGIN EXTENSION
    @staticmethod
    def encode(walk, gradients, dt):
        phase = gradients.reshape(len(gradients),-1) @ walk.reshape(-1,walk.shape[-1])
        return abs(np.exp((-267522187j*dt)*phase).mean(1))

    @staticmethod
    def reconstruct(y,b,x,sigma,spectra,properties):
        return invert(y,b,x,sigma,spectra)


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
    low = (b>0)&(b<=100)
    mask = np.isfinite(y)
    g = np.ones_like(y)
    raw = np.nan_to_num(y)
    f,d = init_tissue(raw,g,b,mask,sigma)
    z = np.nanmedian(np.where(mask.any(1,keepdims=True),y,.8),axis=1,keepdims=True)
    target = (z-(1-f)*np.exp(-d*b/1000))/np.maximum(f,1e-8)
    w = search(target[:,:,low],mask[:,:,low].sum(1,keepdims=True),spectra[:,:,:low.sum()])
    return f.ravel(),d.ravel(),np.repeat(w,t,axis=1),g
