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
    ref = history[0][2].astype(float)
    last = history[min(1,len(history)-1)][2].astype(float)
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
    guess = prior + .2*np.clip(hint-prior, -5, 5)
    # Frame-wise exposure normalization preserves local brightness gradients.
    raw = features[0].astype(float)
    image = raw * (.85 / max(np.quantile(raw, .9), 1e-8))
    edge = gaussian_filter(image, (.71,1.12), order=(0,1), mode=('wrap','nearest'))
    alt = gaussian_filter(features[1], (.52,.93), order=(0,1), mode=('wrap','nearest'))
    edge = edge*.7 + alt*.215
    r0, r1 = ref
    ai, wi = peaks(-edge, guess[0], .019, 2.35)
    inner = r0 + smooth(ai-r0, wi+.012, 12, .14)
    # Propagate the outer boundary with the predicted bulk motion, then
    # look for a local interface of either polarity. No fixed wall area.
    # Reference wall displacement has a free global mode. Use the
    # observed motion of both contours to initialize that mode.
    slope = (inner+r0)/(2*r1 + (inner-r0)*r0/r1)
    anchor = r1 + slope*(inner-r0)
    prop = prior[1] + slope*(inner-prior[0])
    # Estimate the common change in wall thickness from both surfaces.
    # Winsorize proposal errors so swapped rays have limited leverage.
    residual = hint.astype(float)-prior
    drift = np.mean(np.clip(residual[1]-slope*residual[0],-2,2))
    outer = anchor + .25*(prop-anchor) + .47*np.median(prop-anchor) + .18*drift
    bi, vi = peaks(np.abs(edge), outer, .014, 1.45)
    vi /= 1 + ((bi-outer)/1.55)**2
    b = outer + smooth((bi-outer)*vi/(vi+.08), vi+.08, 22, .35)
    z = fit_profile(image, ref, np.stack([inner,b]), prior, drift)
    return project(z), float(7*(wi.mean()+vi.mean())-2)


# Differences of displacement couple the two surfaces locally. Constant
# expansion or contraction of either surface is in the spatial nullspace.
inner_stiffness = .4*curve - .012*D
wall_stiffness = .93*curve - .026*D + .004*(I-1/48)
temporal = .0015


def fit_profile(image, ref, initial, prior, drift):
    # Variable projection for two blurred steps. Per-ray amplitudes and a
    # radial receive-field slope are nuisance parameters, refit at each step.
    z = initial.copy()
    width = 1.02
    noise = np.median(abs(np.diff(image[:,:9],axis=1)))
    image = gaussian_filter1d(image, .68, axis=0, mode='wrap')
    # Estimate local receive-adjusted tissue levels from this frame.
    ridge = np.diag([.3,.2,.35,.6,.6])
    center = np.mean(initial,axis=0)
    myo = sample(image, center[:,None]+np.arange(-1,2)).mean(1)
    blood = sample(image, initial[0,:,None]-np.arange(4,10)).mean(1)
    ext = sample(image, initial[1,:,None]+np.arange(2,4)).mean(1)
    distal = sample(image, initial[1,:,None]+np.arange(5,8)).mean(1)
    levels = np.stack([myo, blood-myo, ext-myo, np.zeros_like(myo), distal-ext],axis=1)
    target = gaussian_filter1d(levels, 2.5, axis=0, mode='wrap')
    target[:,0] = .55*target[:,0]+.45*np.median(myo)
    target[:,4] = .4*target[:,4]+.6*np.median(distal-ext)
    reg = (target@ridge)[:,:,None]
    ratio = (initial[0]+ref[0])/(initial[1]+ref[1])
    coupling = wall_stiffness*ratio
    stiffness = np.block([[inner_stiffness+ratio[:,None]*coupling, -coupling.T],
                          [-coupling, wall_stiffness]])
    # Weak confidence in the external interface increases reliance on
    # memory for bulk displacement relative to the inner contour.
    snr = np.mean(abs(target[:,2]))/max(noise, .01)
    w = .014/(1+(snr/2.6)**6)
    direction = np.r_[-ratio, np.ones(48)]
    bulk = w*np.outer(direction,direction)/48
    forecast = .8*prior+.2*ref
    forecast[1] += .22*drift
    system = stiffness + temporal*np.eye(96) + bulk
    # Intracavitary signal loss near the border relative to deep blood
    # reduces edge reliability. Use coherent angular evidence.
    inward = sample(image, initial[0,:,None]-np.arange(2,5)).mean(1)
    deep = sample(image, initial[0,:,None]-np.arange(6,11)).mean(1)
    drop = gaussian_filter1d(deep-inward,1,mode='wrap')
    pap = 1/(1+(np.maximum(drop,0)/.10)**3)
    for _ in range(3):
        dx = (rad-z[0,:,None])/width
        dy = (rad-z[1,:,None])/width
        # Reduce leverage from remote structures on either side of the wall.
        window = ndtr((dx+8)/2) * ndtr((5-dy)/.8)
        U = np.stack([np.ones_like(dx), ndtr(-dx), ndtr(dy), dx/10, np.maximum(rad-initial[1,:,None]-2,0)/3], 2)
        weight = window
        for sweep in range(2):
            rhs = U.transpose(0,2,1)*weight[:,None,:]
            gram = rhs@U + ridge
            v = np.linalg.solve(gram, rhs@image[:,:,None]+reg)
            err = image-(U@v)[:,:,0]
            if sweep == 0:
                # At the blood-wall transition, dark occlusion is more
                # likely than a positive intensity outlier.
                scale = .135 - .079*np.exp(-.5*(dx+.5)**2)*(err<0)
                weight = window/(1+(err/scale)**2)
        # The slope's derivative is constant and absorbed by the intercept.
        J = np.stack([np.exp(-.5*dx**2)*v[:,1],
                      -np.exp(-.5*dy**2)*v[:,2]], 2)/(width*np.sqrt(2*np.pi))
        Jt = J.transpose(0,2,1)*weight[:,None,:]
        H = Jt@J - (Jt@U)@np.linalg.solve(gram,rhs@J)
        g = (Jt@err[:,:,None])[:,:,0].T
        # Downweight rays where intraluminal tissue obscures the boundary.
        support = np.sum(weight,1)/np.sum(window,1)
        confidence = np.clip((support-.45)/.4, .05, 1.)**2
        H[:,0,0] *= pap
        H[:,0,1] *= pap
        H[:,1,0] *= pap
        g[0] *= pap
        H *= confidence[:,None,None]
        g *= confidence
        g += temporal*(prior-z) - (stiffness@(z-ref).ravel()).reshape(2,48)
        g -= (bulk@(z-forecast).ravel()).reshape(2,48)
        A = system.copy()
        for i in range(2):
            for j in range(2):
                A[rad+48*i,rad+48*j] += H[:,i,j]
        step = np.linalg.solve(A,g.ravel()).reshape(2,48)
        z += np.clip(step,-1.2,1.2)
    return z


def project(z):
    # The minimum of shifted Lipschitz cones preserves nesting and bounds.
    z[0] = np.clip(z[0], 4, 40.99)
    z[1] = np.clip(z[1], z[0]+2.005, 43)
    if np.max(np.abs(z-np.roll(z,1,axis=1))) > 3.99:
        distance = np.abs(rows-rad)
        z = (z[:,None,:] + 3.99*np.minimum(distance,48-distance)).min(axis=2)
    return z
