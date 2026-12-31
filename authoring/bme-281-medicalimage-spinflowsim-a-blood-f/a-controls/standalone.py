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


def gain_fit(raw, signal, valid, x, noise, old=None):
    """Robust affine field plus a spatially coherent step with two free edges."""
    v,t,m = raw.shape
    z = raw-signal
    X = x[:,None,None]
    box = np.zeros_like(raw)
    gain = np.ones_like(raw) if old is None else old
    for it in range(5):
        residual = raw-signal*gain
        cutoff = (2.8 if it<2 else 2.25)*noise
        weights = valid * np.minimum(1,cutoff/np.maximum(abs(residual),1e-9))
        sw = weights*signal**2
        sy = weights*signal*z
        def sums(a):
            return a.sum(0)
        a,b,c = sums(sw)+.04, sums(sw*X), sums(sw*X*X)+.15
        u,h = sums(sy),sums(sy*X)
        determinant = a*c-b*b
        def solve(y1,y2):
            return (c*y1-b*y2)/determinant,(a*y2-b*y1)/determinant
        g0,g1 = solve(u,h)
        if it in (1,3):
            # Trimmed residual sums at several widths find an initial motion interval.
            base = g0+X*g1 if it==1 else intercept+X*slope
            r = np.clip(z-signal*base,-5*noise,5*noise)*signal*valid
            cs = np.concatenate([np.zeros_like(r[:1]),r.cumsum(0)])
            best = np.zeros_like(u)
            start = end = np.zeros_like(u)
            for length in [v//12,v//7,v//5,v//4,3*v//10]:
                length = max(1,length)
                score = abs(cs[length:]-cs[:-length])
                loc = score.argmax(0)
                val = score.max(0)/np.sqrt(length)
                good = val>best
                start = np.where(good,loc,start)
                end = np.where(good,loc+length,end)
                best = np.maximum(best,val)
            mid = ((start+end)//2).astype(int)
            avg = np.take_along_axis(cs,end[None].astype(int),0)[0]-np.take_along_axis(cs,start[None].astype(int),0)[0]
            step = np.clip(avg/np.maximum(end-start,1),-4*noise,4*noise)
            # Refine both breakpoints by the change in robust squared error.
            cost = step*(2*r-step*valid)
            cum = np.concatenate([np.zeros_like(r[:1]),cost.cumsum(0)])
            rows = np.arange(v+1)[:,None,None]
            left = np.where(rows<=mid,cum,np.inf).argmin(0)
            right = np.where(rows>mid,cum,-np.inf).argmax(0)
            box = ((rows[:-1]>=left)&(rows[:-1]<right)).astype(float)
        # Partial out affine terms before testing the interval contrast.
        j,k = sums(sw*box),sums(sw*box*X)
        e0,e1 = solve(j,k)
        den = np.maximum(j-j*e0-k*e1,0)+.02
        amp = (sums(sy*box)-j*g0-k*g1)/den
        amp = np.where(abs(amp)*np.sqrt(den)>4.2*noise,amp,0)
        intercept,slope = g0-e0*amp,g1-e1*amp
        if it>=2:
            intercept -= intercept.mean(0)
            slope -= slope.mean(0)
        gain = 1+intercept+X*slope+box*amp
    return gain.clip(.46,1.54)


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
        f = (f+df).clip(.045,.38)
        d = (d+dd).clip(.35,2.5)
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
        target = (raw/g-(1-f)*tissue)/f
        w = search(target[:,:,low],(g*g*weights)[:,:,low],model[:,:,low])
        vascular = w.reshape(v,t,-1) @ model.reshape(-1,m)
        pred = (1-f)*tissue+f*vascular
        if it in (0,2,5,7):
            g = gain_fit(raw,pred,valid,x,sigma,g)
        df,dd = increment(g*(tissue-vascular),g*(1-f)*scale*tissue,g*pred-raw,weights)
        f = (f+df).clip(.045,.38)
        d = (d+dd).clip(.35,2.5)
        residual = raw-g*((1-f)*np.exp(-scale*d)+f*vascular)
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
