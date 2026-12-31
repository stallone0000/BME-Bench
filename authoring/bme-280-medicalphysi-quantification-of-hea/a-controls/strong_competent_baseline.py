
from scipy.ndimage import gaussian_filter, median_filter
from scipy.special import ndtr


def register(c, edge):
    # Robust translation, followed by inverse mapping of the polar contour.
    b = c['bone']
    shift = np.median(b, axis=1)
    for _ in range(4):
        d2 = ((b-shift[:,None])**2).sum(-1)
        w = np.minimum(1., .64/np.maximum(d2,1.e-8))
        shift = (w[...,None]*b).sum(1)/w.sum(1)[:,None]
    a = edge.shape[-1]
    angle = np.arange(a)*2*np.pi/a
    dx, dy = shift.T[:,:,None,None]
    co, si = np.cos(angle), np.sin(angle)
    radius = c['plan']+edge
    x, y = radius*co-dx, radius*si-dy
    # Subtract planning radius at each displaced angle before resampling.
    q = np.arctan2(y*co-x*si,x*co+y*si)*a/(2*np.pi)
    i = np.floor(q).astype(int)
    j = (i+np.arange(a))%a
    p = c['plan']
    def take(k):
        return np.take_along_axis(p[None],(j+k)%a,-1)
    t = q-i
    interp = take(0) + .5*t*((take(1)-take(-1)) + t*(
        2*take(-1)-5*take(0)+4*take(1)-take(2) +
        t*(-take(-1)+3*take(0)-3*take(1)+take(2))))
    value = np.hypot(x,y)-interp
    near = np.roll(value,-1,-1)
    return value + abs(q)*(np.where(q>0,np.roll(value,1,-1),near)-value)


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
    # Remap with provisional values across holes to avoid boundary bias.
    rough = smooth_fill(case,edge,ok,.93)
    raw = register(case,np.where(ok,edge,rough))
    return case['plan']+smooth_fill(case,raw,ok,.98)


def correct(c):
    # Estimate a slice-dependent radial bias in scanner coordinates.
    # Use a cubic spline basis at 1 mm knots. Fit only detached tissue
    # and air samples. Eliminate per-profile offsets via partial centering.
    h = c['hu']
    r = c['plan'][...,None]+c['offset']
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
