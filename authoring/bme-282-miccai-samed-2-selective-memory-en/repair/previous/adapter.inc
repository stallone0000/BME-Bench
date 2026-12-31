from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.special import ndtr

# Deformation relative to the labelled slice, in radial and wall-thickness modes.
I = np.eye(48)
D = np.roll(I,1,0)+np.roll(I,-1,0)-2*I
curve = D@D
rows = np.arange(48)[:,None]
rad = np.arange(48)
shift = np.arange(-18,19)*.5


def smooth(x, weight, alpha, beta):
    return np.linalg.solve(alpha*curve-beta*D+np.diag(weight),weight*x)


def sample(x, at):
    j = np.clip(at,0,46.999)
    k = j.astype(int)
    return x[rows,k] + (j-k)*(x[rows,k+1]-x[rows,k])


def peaks(edge, center, scale, sigma):
    points = center[:,None]+shift
    amplitude = sample(edge, points)
    ll = np.clip(amplitude/scale,-5,8) - .5*(shift/sigma)**2
    w = np.exp(ll-ll.max(1,keepdims=True))
    w /= w.sum(1,keepdims=True)
    delta = w@shift
    spread = w@(shift**2)-delta**2
    snr = np.sum(w*amplitude,axis=1)/scale
    precision = np.clip((snr-1)/4,.025,1)/(1+spread)
    return center+delta, precision


def decode(t, phase, features, hint, history):
    _,_,ref,_ = history[0]
    _,_,last,_ = history[min(1,len(history)-1)]
    prior = last.copy()
    if len(history)>2:
        i,p,other,q = history[2]
        if i == t-2:
            prior += .62*(last-other)
        elif min(abs(p-phase),1-abs(p-phase)) < .09:
            prior = .55*prior+.45*other
    # Estimate normal flow from the temporal channel around both surfaces.
    avg = features[1] - .5*features[2]
    grad = np.gradient(avg,axis=1)
    focus = np.exp(-.5*((rad-last[...,None])/1.9)**2)
    dot = np.sum(focus*grad*features[2],axis=2)
    power = np.sum(focus*grad**2,axis=2)
    vel = -gaussian_filter1d(dot,1.6,mode='wrap')/(.028+gaussian_filter1d(power,1.6,mode='wrap'))
    prior = .36*prior+.64*(last+vel)
    guess = .78*prior+.22*hint
    # Signed edge evidence in both polarities.
    image = features[0]
    edge = gaussian_filter(image,(.71,1.12),order=(0,1),mode=('wrap','nearest'))
    alt = gaussian_filter(features[1],(.52,.93),order=(0,1),mode=('wrap','nearest'))
    edge = edge*.7+alt*.215
    r0, r1 = ref.astype(float)
    mass = (r1*r1-r0*r0)
    a0,wa = peaks(-edge,guess[0],.019,2.35)
    d = smooth(a0-r0,wa+.012,6,.14)
    # Track large-scale wall expansion, then fit a smooth residual in
    # the normal direction. Allow through-plane mass change.
    inner = r0+d
    outer = np.sqrt(inner**2+mass)
    ai,wi = peaks(-edge,inner,.015,1.65)
    bi,vi = peaks(edge,outer,.014,1.9)
    wi /= 1+((ai-inner)/1.6)**2
    vi /= 1+((bi-outer)/1.55)**2
    slope = inner/outer
    w = wi+vi*slope**2+.015
    y = (wi*(ai-inner)+vi*slope*(bi-outer)+.015*(guess[0]-inner))/w
    d = smooth(d+y,w,6,.065)
    base = np.sqrt((r0+d)**2+mass)
    corr = smooth((bi-base)*vi/(vi+.42),vi+.42,24,.3)
    a = r0+d
    b = np.sqrt(a*a+mass)+corr
    out = fit_profile(image,ref,np.stack([a,b]),prior).clip(4,43)
    out[1] = np.maximum(out[1],out[0]+2.01)
    return out, float(7*(wi.mean()+vi.mean())-2)


def fit_profile(image, ref, initial, prior):
    # Fit a partial-volume profile. Eliminate local receive gains and
    # tissue levels with a ridge prior before solving for normal motion.
    r0,r1 = ref.astype(float)
    z = initial.copy()
    mass = r1*r1-r0*r0
    grid = np.arange(48)[None,:]
    eye = np.eye(48)
    penalty = np.diag([2.,1.,1.,4.])
    template = np.array([.245,.43,.25,.14])
    for it in range(3):
        a,b = z
        dx = (grid-a[:,None])/1.08
        dy = (grid-b[:,None])/1.08
        U = np.stack([np.ones_like(dx), ndtr(-dx),ndtr(dy),ndtr(dy-4.6)],2)
        Ut = U.transpose(0,2,1)
        # First pass for the appearance coefficients.
        v = np.linalg.solve(Ut@U+penalty,Ut@image[:,:,None]+(penalty@template)[None,:,None])
        err = image-(U@v)[:,:,0]
        robust = 1/(1+(err/.17)**2)
        rhs = Ut*robust[:,None,:]
        gram = rhs@U+penalty
        v = np.linalg.solve(gram,rhs@image[:,:,None]+(penalty@template)[None,:,None])
        err = image-(U@v)[:,:,0]
        J = np.stack([np.exp(-.5*dx**2)*v[:,1],
                     -np.exp(-.5*dy**2)*v[:,2]],2)*.37
        Jt = J.transpose(0,2,1)*robust[:,None,:]
        H = Jt@J - (Jt@U)@np.linalg.solve(gram,rhs@J)
        g = (Jt@err[:,:,None])[:,:,0].T
        # Periodic deformation with a compliant, locally area-preserving wall.
        expected = np.sqrt(a*a+mass)
        slope = a/expected
        wall = b-expected
        K = .0012*eye+.93*curve-.026*D
        L = .4*curve-.012*D
        W = .0015
        A = np.block([[L+np.diag(H[:,0,0]+W)+slope[:,None]*K*slope[None,:],
                      np.diag(H[:,0,1])-slope[:,None]*K],
                      [np.diag(H[:,1,0])-K*slope[None,:],K+np.diag(H[:,1,1]+W)]])
        g[0] += slope*(K@wall)-L@(a-r0)
        g[1] -= K@wall
        g += W*(prior-z)
        step = np.linalg.solve(A,g.ravel()).reshape(2,48)
        z += np.clip(step,-1.2,1.2)
    return z
