
from scipy.ndimage import gaussian_filter, median_filter
from scipy.special import ndtr



def pose(c):
    # Consensus initialization with short, stratified minimal subsets.
    z, a = c['plan'].shape
    x,y,h = c['anchors'].T
    u = h*(2./(3*(z-1)))-1.
    o = np.ones_like(x)
    b = np.zeros_like(x)
    M = np.stack([np.stack([o,b,-y,u,b,-u*y],-1),
                  np.stack([b,o,x,b,u,u*x],-1)],1)
    d = c['bone'][0]
    idx = np.random.default_rng(405).integers(0,8,(80,6))+np.arange(6)//2*8
    L = M[idx].reshape(len(idx),12,6)
    Lt = L.transpose(0,2,1)
    par = np.linalg.solve(Lt@L+.002*np.eye(6),Lt@d[idx].reshape(len(idx),12,1))[:,:,0]
    err = ((par@M.reshape(-1,6).T-d.ravel()).reshape(len(idx),24,2)**2).sum(-1)
    p = par[np.minimum(err,.42**2).sum(1).argmin()]
    for cutoff in [.48,.4,.38,.38]:
        r = p[2]+u*p[5]
        sn,cs = np.sin(r),np.cos(r)
        off = np.stack([(cs-1)*x-sn*y,(cs-1)*y+sn*x],-1)
        resid = d-off-p[:2]-u[:,None]*p[3:5]
        M[:,:,2] = np.stack([-sn*x-cs*y,cs*x-sn*y],-1)
        M[:,:,5] = u[:,None]*M[:,:,2]
        w = 1/(1+(np.linalg.norm(resid,axis=1)/cutoff)**6)
        mt = (M*w[:,None,None]).reshape(-1,6).T
        p += np.linalg.solve(mt@M.reshape(-1,6)+1.e-7*np.eye(6),mt@resid.ravel())
    return (p[:3]+np.linspace(-1,1,z)[:,None]*p[3:]).T[:,:,None]


def register(c, edge, ok):
    # Back-project measured endpoints. Compare with the planning polygon at
    # the displaced angle before scattering residuals onto planning vertices.
    p = c['plan']
    z,a = p.shape
    angle = np.arange(a)*2*np.pi/a
    dx,dy,yaw = pose(c)
    co,si = np.cos(angle),np.sin(angle)
    radius = p+edge[0]
    x,y = radius*co-dx,radius*si-dy
    q = (np.arctan2(y*co-x*si,x*co+y*si)-yaw)*a/(2*np.pi)
    j = np.floor(q).astype(int)
    t = q-j
    left = (np.arange(a)+j)%a + a*np.arange(z)[:,None]
    right = (np.arange(a)+j+1)%a + a*np.arange(z)[:,None]
    step = 2*np.pi/a
    base = np.sin(step)/(np.sin((1-t)*step)/p.ravel()[left]+np.sin(t*step)/p.ravel()[right])
    d = np.hypot(x,y)-base
    def scatter(v):
        l = np.bincount(left.ravel(), ((1-t)*v).ravel(),minlength=p.size)
        r = np.bincount(right.ravel(),(t*v).ravel(),minlength=p.size)
        return (l+r).reshape(edge.shape)
    weight = scatter(ok[0])
    return scatter(ok[0]*d)/weight.clip(.05),weight>.45

def detector(c):
    # Detached profile segments provide a noisy circular array. Focus the
    # spectrum by correcting the angular phase of each possible source.
    from scipy.optimize import minimize
    z,a = c['plan'].shape
    theta = 2*np.pi*np.arange(a)/a
    dirs = np.stack([np.cos(theta),np.sin(theta)],-1)
    h = np.nan_to_num(c['hu'][0])
    sel = np.r_[0:7,26:33]
    y = h[...,sel].reshape(z,a,2,7)
    y = (y-y.mean(-1,keepdims=True)).reshape(z,a,14)
    f = np.arange(.48,2.04,.065)
    u = np.linspace(-1.,1.,z)
    X = np.exp(-1j*c['offset'][sel,None]*f)
    spec = (y.reshape(-1,14)@X).reshape(z,a,-1)
    spec *= np.exp(-1j*c['plan'][...,None]*f)
    # Axial subarrays retain coherence under tilt.
    groups = np.array_split(np.arange(z),4)
    U = np.array([u[g].mean() for g in groups])
    S = np.stack([spec[g].sum(0) for g in groups])
    S /= np.linalg.norm(S)+1.e-10
    grid = np.arange(-3.6,3.61,1.2)
    trial = np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    ph = np.exp(1j*(trial@dirs.T)[...,None]*f)
    energy = np.abs(np.matmul(S.transpose(2,0,1),ph.transpose(2,1,0)))**2
    start = np.linalg.lstsq(np.stack([np.ones_like(U),U],1),
                            trial[energy.sum(0).argmax(1)],rcond=None)[0]
    def fun(p):
        v = p[:2]+U[:,None]*p[2:]
        shifted = S*np.exp(1j*(v@dirs.T)[...,None]*f)
        total = shifted.sum(1,keepdims=True)
        grad = (2.*(shifted*total.conj()).imag*f).sum(2)@dirs
        return -np.sum(abs(total)**2),np.r_[grad.sum(0),U@grad]
    fit = minimize(fun,start.ravel(),jac=True,method='BFGS',options=dict(maxiter=12,gtol=.0002))
    return fit.x, dirs


def blur(x, scale):
    return gaussian_filter(x,(0,scale,scale),mode=('nearest','reflect','wrap'))


def smooth_fill(c, raw, ok, scale):
    # Spatial estimates, then fill through time relative to the planning contour.
    wt = blur(ok.astype(float), scale)
    base = blur(raw*ok,scale)/wt.clip(.001)
    for s in [1.7,3.,5.]:
        den = blur(ok.astype(float),s)
        base = np.where(wt>.1,base,blur(raw*ok,s)/den.clip(.001))
        wt = np.maximum(wt,den)
    error = raw-base
    good = ok/(1+(error/.65)**4)
    den = blur(good,scale)
    est = blur(raw*good,scale)/den.clip(.001)
    base = np.where(den>.12,est,base)
    t = c['fx'][:,None,None]
    confid = np.minimum(den*2,1.)
    slope = (confid*t*base).sum(0)/(confid*t*t).sum(0).clip(.01)
    residual = base - slope*t
    loc = blur(confid*residual,3.)/blur(confid,3.).clip(.01)
    blend = np.clip(den*3,0,1)
    return blend*base+(1-blend)*(slope*t+loc)


def prepare(c):
    v = 1.+np.nan_to_num(c['hu'],nan=-1000.)/1000
    ok = np.isfinite(c['hu'][...,0])
    lo = blur(v[...,-7:].mean(-1),1.45)/blur(ok.astype(float),1.45).clip(.01)
    hi = blur(v[...,:5].mean(-1),1.45)/blur(ok.astype(float),1.45).clip(.01)
    v = (v-lo[...,None])/(hi-lo).clip(.75,1.25)[...,None]
    s = c['sigma'][:,None,None,None]
    m = (c['mask']-c['plan'])[None,...,None]
    a = c['plastic'][None,...,None]
    r = c['offset']
    shell = a*(ndtr((m+c['thickness']-r)/s)-ndtr((m-r)/s))
    clean = v-shell
    k = np.argmax(np.cumsum(clean-.5,-1),-1).clip(0,len(r)-2)
    h = np.take_along_axis(clean,k[...,None]+np.arange(2),-1)
    initial = r[k]+((h[...,0]-.5)/(h[...,0]-h[...,1]).clip(.01)).clip(0,1)
    return v,ok,s,m,a,r,np.where(ok,initial,0.)

def recover(case):
    case = correct(case)
    v, ok, s, m, a, r, edge = prepare(case)
    for _ in range(4):
        inner = np.maximum(m,edge[...,None]+.1)
        shell = a*(ndtr((inner+case['thickness']-r)/s)-ndtr((inner-r)/s))
        x = (edge[...,None]-r)/s
        deriv = .39894228*np.exp(-.5*x*x)/s
        res = v-shell-ndtr(x)
        weight = deriv/np.hypot(.23,res)
        step = (res*weight).sum(-1)/(deriv*weight).sum(-1).clip(.01)
        edge += np.clip(step,-1.,1.)*ok
    raw, ok = register(case,edge,ok)
    history = case['history']
    base = smooth_fill(case,raw,ok,1.)
    if len(history):
        prior = history[-1:]-case['plan']
        filled = prior + smooth_fill(case,raw-prior,ok,1.25)
        base = np.where(ok, .7*base+.3*filled,filled)
    return case['plan']+base


def correct(c):
    # Estimate a slice-dependent radial bias in scanner coordinates.
    # Use a cubic spline basis at 1 mm knots. Fit only detached tissue
    # and air samples. Eliminate per-profile offsets via partial centering.
    h = c['hu']
    axis, dirs = detector(c)
    u = np.linspace(-1.,1.,len(c['plan']))
    xy = axis[:2]+u[:,None]*axis[2:]
    s = c['plan'][...,None]+c['offset']
    r = np.hypot(s*dirs[:,0,None]-xy[:,0,None,None],s*dirs[:,1,None]-xy[:,1,None,None])
    origin = int(np.floor(r.min()))-2
    K = int(r.max()-origin)+4
    i = r.astype(int)-origin
    x = r-origin-i
    B = [(1-x)**3/6, (4-6*x*x+3*x**3)/6, (1+3*x+3*x*x-3*x**3)/6,x**3/6]
    T,Z,A,N = h.shape
    idx = i + K*np.arange(Z)[:,None,None]
    good = np.isfinite(h[...,0])
    # Independent support on the two sides. Restrict the fit where
    # regression, edema and blurred polymer could contaminate calibration.
    tail = np.r_[0:7,26:33]
    q = np.nan_to_num(h[...,tail]).reshape(T,Z,A,2,7)
    q = (q-q.mean(-1,keepdims=True)).reshape(T,Z,-1)
    D = np.diff(np.eye(K),axis=0)
    L = D.T@D
    from scipy.sparse import csr_matrix
    from scipy.ndimage import gaussian_filter1d
    out = np.empty_like(h)
    J = i[...,tail].reshape(-1)
    rr = np.arange(len(J))[:,None]
    cols = J[:,None]+np.arange(-1,3)
    weights = np.stack([b[...,tail].ravel() for b in B],axis=1)
    basis = csr_matrix((weights.ravel(),(np.broadcast_to(rr,cols.shape).ravel(),cols.ravel())),
                       shape=(len(J),K))
    # For sample-mean removal subtract each 7-point block mean.
    from scipy.sparse import kron,eye
    centered = (kron(eye(len(J)//7),np.eye(7)-1./7,format='csr')@basis).tocsr()
    penalty = .18*np.eye(K)+.08*L@L
    for t in range(T):
        mats, rhs = [], []
        for z in range(Z):
            F = centered[z*A*14:(z+1)*A*14]
            valid = np.repeat(good[t,z],14)
            F = F[valid]
            mats.append((F.T@F).toarray())
            rhs.append(F.T@q[t,z,valid])
        # Shrink poorly supported radial bins toward the global ring estimate.
        common = np.linalg.solve(np.sum(mats,0)+penalty,np.sum(rhs,0))
        reg = penalty + 1.5*np.eye(K)
        local = gaussian_filter1d(np.array(mats),1.8,axis=0)
        data = gaussian_filter1d(np.array(rhs),1.8,axis=0)
        u = np.linalg.solve(local+reg,(data+1.5*common)[...,None]).ravel()
        out[t] = h[t]-sum(b*u[idx+j-1] for j,b in enumerate(B))
    return dict(c,hu=out)
