import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment


Y, X = np.mgrid[:64,:64]


def design(f):
    x, y, w, h, t, a = f.T
    x, y, z = (x-31.5)/18, (y-31.5)/20, (a-.09)/.03
    side = np.sign(x)
    return np.column_stack([np.ones(len(f)), x, y, side, x*y, x*x, y*y,
                            z, x*z, y*z, side*y, side*x*x, np.tanh(x*3)-side])


def local(f, radius):
    dy, dx = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2,-1)
    x, y = np.rint(f[:,:2]).astype(int).T
    return np.clip(x[:,None]+dx,0,63), np.clip(y[:,None]+dy,0,63)


def template(p, x, y, gradient=False):
    mx,my,w,h,t,a = p.T[:,:,None]
    c,s = np.cos(t), np.sin(t)
    dx,dy = x-mx,y-my
    r,b = (c*dx+s*dy)/w,(c*dy-s*dx)/h
    g = np.exp(-.5*(r*r+b*b))
    val = a*g
    if not gradient:
        return val
    return val, np.stack([val*(c*r/w-s*b/h), val*(s*r/w+c*b/h),
                          val*r*r/w, val*b*b/h, val*r*b*(w/h-h/w),g],1)


def render(p):
    return template(p.reshape(-1,6), X.reshape(1,-1), Y.reshape(1,-1)).reshape(-1,4,64,64)


def step(J, err, weight, damp, delta):
    H = (J*weight[:,None]) @ J.transpose(0,2,1) + np.eye(6)*damp[:,None]
    b = np.einsum('nki,ni->nk',J,err*weight)-damp*delta
    return np.linalg.solve(H,b[...,None])[...,0]


def regress(A, d, scale, penalty):
    d = d.reshape(len(A),-1)
    weight = np.ones((len(A),1))
    for _ in range(6):
        coef = np.linalg.solve((A*weight).T@A+np.diag(penalty),(A*weight).T@d)
        weight = 1/(1+np.mean(((A@coef-d)/scale)**2,1,keepdims=True)/5)
    return coef


def train(images, reports):
    # Obtain correspondences by whole-study assignment, then separate
    # overlapping components by residual fitting in native coordinates.
    f = reports.reshape(-1,6).astype(float)
    A = design(f)
    penalty = [.01,.05,.05,.05,.1,.1,.1,.05,.1,.1,.5,.3,.12]
    smooth = gaussian_filter(images,(0,.75,.75))
    peaks = (smooth==maximum_filter(smooth,(1,5,5))) & (smooth>.018)
    mu = f[:,:2].copy()
    for it in range(4):
        loc = np.full_like(mu,np.nan)
        for i,mask in enumerate(peaks):
            y,x = np.where(mask)
            centers = np.column_stack([x,y])
            idx = slice(4*i,4*i+4)
            cost = ((mu[idx,None]-centers)**2).sum(2)
            cost += 22*(np.log(smooth[i,y,x]/f[idx,5,None])+.12)**2
            l,r = linear_sum_assignment(cost)
            loc[4*i+l] = centers[r]
        ok = np.isfinite(loc[:,0])
        coef = regress(A[ok],(loc-f[:,:2])[ok],1.,penalty)
        mu = f[:,:2]+A@coef
    p = f.copy()
    p[:,:2] = mu
    x,y = local(p,9)
    idx = np.arange(len(p))[:,None]//4
    target = images[idx,y,x]
    prior = p.copy()
    span = np.array([1.,1.,.6,.45,.28,.035])
    for _ in range(7):
        g,J = template(p,x,y,True)
        err = target-g
        for k in (1,2,3):
            err -= template(np.roll(p.reshape(-1,4,6),k,axis=1).reshape(-1,6),x,y)
        update = step(J,err,1/np.sqrt(1+(err/.022)**2),(.006/span)**2, p-prior)
        p += .85*np.clip(update,-span,span)
        p[:,2:4] = p[:,2:4].clip(.6,7)
        p[:,5] = p[:,5].clip(.015,.25)
    coef = regress(A,p[:,:2]-f[:,:2],.38,penalty)
    gain = regress(A,np.log(p[:,5]/f[:,5]),.06,np.array(penalty)*8)
    # Model changes of the log axes and principal direction, modulo pi.
    d = p[:,2:5]-f[:,2:5]
    d[:,:2] = np.log(p[:,2:4]/f[:,2:4])
    d[:,2] = (d[:,2]+np.pi/2)%np.pi-np.pi/2
    B = shape_basis(f)
    shape = regress(B,d,[.06,.06,.095],[.05]+[1.]*(B.shape[1]-1))
    return coef,gain,shape


def shape_basis(f):
    A = design(f)
    c,s = np.cos(2*f[:,4]), np.sin(2*f[:,4])
    return np.column_stack([A[:, :7],A[:,12], A[:,:4]*c[:,None], A[:,:4]*s[:,None]])


def predict(reports, model):
    coef,gain,shape = model
    f = reports.reshape(-1,6).astype(float)
    A,B = design(f),shape_basis(f)
    f[:,:2] = (f[:,:2]+A@coef).clip(2,61)
    f[:,5] *= np.exp((A@gain).ravel().clip(-.5,.4))
    d = B@shape
    f[:,2:4] *= np.exp(d[:,:2].clip(-.4,.4))
    f[:,4] += d[:,2].clip(-.35,.35)
    return f.reshape(reports.shape)


def high(z):
    return z-gaussian_filter(z,(0,4.,4.))


def register(images, anchor):
    # Profile over two unknown coefficients for every discrete translation.
    ref = high(render(anchor).sum(1))
    obs = high(images.astype(float))
    R = np.fft.rfft2(ref)
    def correlation(spec):
        return np.fft.irfft2((spec*R.conj()).sum(0))
    ac = correlation(R)
    cross = correlation(np.fft.rfft2(obs))
    a = ac/ac[0,0]
    b = cross/ac[0,0]
    score = (b-a*b[0,0])/np.sqrt((1-a*a).clip(1e-6))
    grid = (np.arange(64)+32)%64-32
    score[np.hypot(grid[:,None],grid)<3] = -np.inf
    y,x = np.unravel_index(np.argmax(score),score.shape)
    current = anchor.copy()
    for dim,j in enumerate((x,y)):
        v = np.take(score[:,x] if dim else score[y], [j-1,j,j+1],mode='wrap')
        offset = .5*(v[2]-v[0])/(2*v[1]-v[0]-v[2]) if np.isfinite(v).all() else 0.
        current[...,dim] = np.clip(current[...,dim]+grid[j]+offset,2,61)
    live = high(render(current).sum(1))
    U = np.stack([ref.ravel(),live.ravel()])
    ghost,amp = np.linalg.solve(U@U.T,U@obs.ravel())
    return current,ghost,np.clip(amp/.645,.68,1.37)


_cache = None

def calibrate(images,reports):
    global _cache
    if _cache is None or not (np.array_equal(images,_cache[0]) and np.array_equal(reports,_cache[1])):
        _cache = (images.copy(),reports.copy(),train(images,reports))
    return _cache[2]
