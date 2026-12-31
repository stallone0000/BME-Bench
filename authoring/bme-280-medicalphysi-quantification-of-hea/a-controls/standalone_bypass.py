"""GPL-3.0, modified 2026-12-31 for array input and polar contours."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import KDTree

def get_contour_z_spacing(contours):
    z_vals = np.array(list(set(contours[:,2])))
    z_vals = z_vals[~(np.isnan(z_vals))]
    sorted_z = np.array(sorted(z_vals))
    diff_arr = sorted_z[:-1] - sorted_z[1:]
    return abs(np.mean(diff_arr))


def trim_contours_to_match_z(contours_1, contours_2): # 1: body, 2: PTV
    spacing_z = get_contour_z_spacing(contours_1)
    max_z = max(contours_1[:,2]) - 3*spacing_z
    min_z = min(contours_1[:,2]) + 3*spacing_z
    contours_1 = np.array([x for x in contours_1 if x[2] < max_z and x[2] > min_z])
    contours_2 = np.array([x for x in contours_2 if x[2] < max_z and x[2] > min_z])
    return contours_1, contours_2

def get_min_mandible_slice(body,mandible):
    minimum_mandible = min(mandible[:,2])
    zs_body = (body)[:,2]
    zs_body_clean = zs_body[~(np.isnan(zs_body))]
    z_position = np.argmin(abs(zs_body_clean - minimum_mandible))
    resulted_slice = zs_body_clean[z_position]
    return resulted_slice


def trim_contours_to_match_zs_neck(contours_1, contours_2,z_min,z_max): # 1: body, 2: PTV

    spacing_z = get_contour_z_spacing(contours_1)

    max_z = z_max
    min_z = z_min + 3*spacing_z

    contours_1 = np.array([x for x in contours_1 if x[2] <= max_z and x[2] >= min_z])
    contours_2 = np.array([x for x in contours_2 if x[2] <= max_z and x[2] >= min_z])
    return contours_1, contours_2

def get_dist_mask_body(mask,body):
    tree = body if isinstance(body, KDTree) else KDTree(body.points)
    d_kdtree, idx = tree.query(mask.points)

    return np.max(d_kdtree),np.mean(d_kdtree),np.std(d_kdtree)

def get_distances_of_points_from_cloud(points, cloud):
    tree = KDTree(cloud.points)
    dist_points, idxes_cloud = tree.query(points.points)
    return dist_points


def cloud(points):
    return SimpleNamespace(points=points)


def points(r):
    z, a = r.shape
    angle = 2*np.pi*np.arange(a)/a
    return np.stack((r*np.cos(angle), r*np.sin(angle),
                     np.broadcast_to(3.*np.arange(z)[:, None], r.shape)), -1).reshape(-1, 3)


def get_distances_from_contours(contours_PTV, contours_body):
    # Paired points on common rays replace the mesh membership test.
    contours_body, contours_PTV = trim_contours_to_match_z(contours_body, contours_PTV)
    inside = (contours_body[:, :2]**2).sum(1) >= (contours_PTV[:, :2]**2).sum(1)
    inner_PTV, outer_PTV = cloud(contours_PTV[inside]), cloud(contours_PTV[~inside])
    cloud_body = cloud(contours_body)
    distances = np.empty(len(inside))
    if len(outer_PTV.points) > 0:
        distances_outer = -1*get_distances_of_points_from_cloud(outer_PTV, cloud_body)
        distances_inner = get_distances_of_points_from_cloud(inner_PTV, cloud_body)
        distances[~inside], distances[inside] = distances_outer, distances_inner
    else:
        distances = get_distances_of_points_from_cloud(inner_PTV, cloud_body)
    return distances


def measure(r, case):
    z, a = r.shape
    body = points(r)
    ptv = get_distances_from_contours(points(case['target']), body)
    ptv = ptv.reshape(-1, a)[:, np.abs(np.cos(2*np.pi*np.arange(a)/a)) > .60]
    top = get_min_mandible_slice(body, case['jaw']) - 3
    neck, mask = trim_contours_to_match_zs_neck(body, points(case['mask']), 0, top)
    xy = neck[:, :2].reshape(-1, a, 2)
    area = np.sum(xy[:, :, 0]*np.roll(xy[:, :, 1], -1, 1)
                  - xy[:, :, 1]*np.roll(xy[:, :, 0], -1, 1), axis=1)/2
    # Cache the body index across mask sectors.
    tree = KDTree(neck)
    gaps = [get_dist_mask_body(cloud(s.reshape(-1, 3)), tree)[0]
            for s in np.split(mask.reshape(-1, a, 3), 8, 1)]
    return ptv, gaps, area


# Append your implementation below. The last definition of recover is used.
def recover(case):
    raise NotImplementedError("Recover registered surface radii")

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
    # Pool neighbouring directions during the coarse search.
    S = S.reshape(4,a//4,4,-1).sum(2)
    coarse = dirs.reshape(-1,4,2).mean(1)
    S /= np.linalg.norm(S)+1.e-10
    grid = np.arange(-3.6,3.61,1.2)
    trial = np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    ph = np.exp(1j*(trial@coarse.T)[...,None]*f)
    energy = np.abs(np.matmul(S.transpose(2,0,1),ph.transpose(2,1,0)))**2
    start = np.linalg.lstsq(np.stack([np.ones_like(U),U],1),
                            trial[energy.sum(0).argmax(1)],rcond=None)[0]
    def fun(p):
        v = p[:2]+U[:,None]*p[2:]
        shifted = S*np.exp(1j*(v@coarse.T)[...,None]*f)
        total = shifted.sum(1,keepdims=True)
        grad = (2.*(shifted*total.conj()).imag*f).sum(2)@coarse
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
def correct(c):
    # Identify coherent radial modes from data away from the interfaces.
    # Regress sine/cosine coefficients on each row, with axial regularity.
    from scipy.ndimage import gaussian_filter1d
    axis, dirs = detector(c)
    u = np.linspace(-1.,1.,len(c['plan']))
    def radius():
        xy = axis[:2]+u[:,None]*axis[2:]
        along = xy@dirs.T
        trans = xy[:,0,None]*dirs[:,1]-xy[:,1,None]*dirs[:,0]
        v = c['plan']-along
        return v+trans**2/(2*v)
    origin = radius()
    r = origin[...,None] + c['offset']
    Z,A,N = r.shape
    sel = np.r_[0:7,26:33]
    x = r[...,sel].reshape(Z,-1)
    out = np.empty_like(c['hu'])
    def center(u):
        v = u.reshape(Z,A,2,7,-1)
        return (v-v.mean(axis=3,keepdims=True)).reshape(Z,A*14,-1)
    # Factor each sampled wave into an angular origin term and a
    # common radial term. Reuse all previously fitted basis columns.
    def wave(f):
        p = origin[...,None]*f
        q = c['offset']*f
        cp, sp = np.cos(p), np.sin(p)
        cq, sq = np.cos(q), np.sin(q)
        return cp*cq-sp*sq, sp*cq+cp*sq
    # The residual has zero sum within each side of each profile.
    # A gridded spectrum gives its correlation with centred harmonics.
    index = np.rint(10*(x.ravel()-x.min())).astype(int)
    length = 16384
    freq = np.fft.rfftfreq(length,.1)*2*np.pi
    norm = (1.-np.sinc(3.5*freq/np.pi)**2 / np.sinc(.5*freq/np.pi).clip(.01)**2)
    norm = np.where((freq>.45)&(freq<1.99),norm.clip(.2),np.inf)
    for k,h in enumerate(c['hu']):
        weight = np.repeat(np.isfinite(h[...,0]),14,axis=1)[...,None]
        y = center(np.nan_to_num(h[...,sel]))
        residual = y
        waves, columns, frequencies = [], [], []
        for _ in range(6):
            grid = np.bincount(index,weights=residual.ravel())
            power = abs(np.fft.rfft(grid,length)/x.size)**2/norm
            if power.max()<80:
                break
            frequencies.append(freq[power.argmax()])
            for field in wave(frequencies[-1]):
                waves.append(field)
                columns.append(center(field[...,sel]))
            b = np.concatenate(columns,axis=-1)
            bt = (b*weight).transpose(0,2,1)
            gram = gaussian_filter1d(bt@b,1.25,axis=0)
            obs = gaussian_filter1d(bt@y,1.25,axis=0)
            coef = np.linalg.solve(gram+1.1*np.eye(len(waves)),obs)
            residual = y-weight*(b@coef)
        if not waves:
            out[k] = h
            continue
        # Refine the axis from the phase derivative of the fitted pattern.
        # The coefficients describe a shared pattern, while a shift causes
        # an azimuthally modulated phase error even within one plane.
        deriv = coef.copy()
        deriv[:,0::2] = coef[:,1::2]*np.array(frequencies)[None,:,None]
        deriv[:,1::2] = -coef[:,0::2]*np.array(frequencies)[None,:,None]
        slope = (b@deriv).reshape(Z,A,14)
        jac = np.concatenate([np.broadcast_to(-dirs,(Z,A,2)),
                             -u[:,None,None]*dirs],axis=2).reshape(-1,4)
        d = (slope*slope).sum(-1).ravel()
        rhs = (slope*residual.reshape(Z,A,14)).sum(-1).ravel()
        system = jac.T@(jac*d[:,None])
        axis += np.linalg.solve(system+1e-6*np.eye(4),jac.T@rhs).clip(-.5,.5)
        origin = radius()
        out[k] = h
        for j, f in enumerate(frequencies):
            cs,sn = wave(f)
            out[k] -= cs*coef[:,2*j,0,None,None]+sn*coef[:,2*j+1,0,None,None]
    return dict(c,hu=out)


from numba import njit

# Joint Gaussian CDF and density table. Linear interpolation at 1/512
# standard deviation spacing over the effective support of the PSF.
_grid = np.arange(-4096,4097)/512.
_table = np.column_stack([ndtr(_grid), np.exp(-.5*_grid**2)/np.sqrt(2*np.pi)])


@njit
def kernel(x):
    p = min(8191.999999,max(0.,4096.+512.*x))
    i = int(p)
    t = p-i
    return ((1-t)*_table[i,0]+t*_table[i+1,0],
            (1-t)*_table[i,1]+t*_table[i+1,1])


@njit
def fit_ray(values, r, edge, s, m, a, width):
    # Compare two constrained fits. One has a gap and uncertain shell
    # position. In contact the shell moves with the external contour.
    result = edge
    best = np.inf
    inv = 1./s
    for contact in (False,True):
        if contact and edge < m-2.5:
            continue
        skin = max(edge,m-.1) if contact else edge
        shift = gain = 0.
        for it in range(5):
            inner = skin+.1 if contact else m+shift
            gg, bb, hh = .002, 2.4, .37
            gs = 0.
            gr, br, hr = 0., -2.4*gain, -.37*shift
            cost = 0.
            for j in range(len(r)):
                x = (skin-r[j])*inv
                y = (inner-r[j])*inv
                z = y+width*inv
                tissue, gx = kernel(x)
                c1, gy = kernel(y)
                c2, gz = kernel(z)
                sheet = c2-c1
                res = values[j]-tissue-(a+gain)*sheet
                cost += res*res
                wall = (a+gain)*(gz-gy)*inv
                grad = gx*inv+(wall if contact else 0.)
                gg += grad*grad
                bb += sheet*sheet
                hh += wall*wall
                gs += grad*sheet
                gr += grad*res
                br += sheet*res
                hr += wall*res
            if it == 4:
                overlap = min(0.,skin-m+.12) if contact else max(0.,skin-inner)
                cost += .37*shift**2+2.4*gain**2+.36*overlap**2
                if cost < best:
                    result, best = skin, cost
                break
            if not contact:
                shift += hr/hh
            # Eliminate material fill from the local normal equations.
            step = (gr-gs*br/bb)/(gg-gs*gs/bb)
            gain += (br-gs*step)/bb
            skin += min(1.,max(-1.,step))
    return result


@njit
def fit_profiles(v, ok, sigma, mask, plastic, r, edge, width):
    out = np.zeros_like(edge)
    for t in range(len(v)):
        for i in range(v.shape[1]):
            for j in range(v.shape[2]):
                if ok[t,i,j]:
                    out[t,i,j] = fit_ray(v[t,i,j], r, edge[t,i,j], sigma[t],
                                         mask[i,j], plastic[i,j], width)
    return out


def deblend(c):
    v, ok, s, m, a, r, edge = prepare(c)
    return fit_profiles(v,ok,s.ravel(),m[0,:,:,0],a[0,:,:,0],r,edge,
                        float(c['thickness'])), ok


def regularize(c, raw, ok):
    base = smooth_fill(c,raw,ok,1.)
    past = c['history']-c['plan']
    if len(past):
        prior = past[-1:]*min(1.5, c['fx'][0]/[1,3,5,8,10,12][len(past)-1])
    else:
        prior = np.zeros_like(base)
    y = base
    for outer in range(3):
        conf = ok/(1+((raw-y)/.72)**4)
        pred = prior + blur(conf*(y-prior),2.3)/blur(conf,2.3).clip(.01)
        if not outer:
            y = np.where(ok,y,pred)
        for _ in range(26):
            d = np.roll(y,1,2)+np.roll(y,-1,2)-2*y
            grad = np.roll(d,1,2)+np.roll(d,-1,2)-2*d
            e = np.diff(y,n=2,axis=1)
            grad[:,:-2] += .8*e
            grad[:,1:-1] -= 1.6*e
            grad[:,2:] += .8*e
            y = y+.068*(conf*(raw-y)+.21*(pred-y)-.84*grad)
    # Forward polygon interpolation and the return scatter both damp
    # focal extrema. Apply a band-limited inverse in regions of tissue
    # loss, where the shell is less likely to contaminate the transition.
    contraction = np.clip((-y-2.)/3.,0.,1.)
    return y + .52*contraction*(blur(y,.65)-blur(y,1.3))


def recover(case):
    case = correct(case)
    edge, ok = deblend(case)
    raw,ok = register(case,edge,ok)
    return case['plan'] + regularize(case,raw,ok)
