def transport(d):
    """Build no-slip vector potentials in normalized disk coordinates."""
    from numpy.polynomial.legendre import legvander, legder
    j = d.section
    x,y = d.uv.T
    r2 = x*x+y*y
    b = np.maximum(0.,1-r2)
    b[d.wall] = 0.
    R = d.radius[j]
    U = d.flux/(np.pi*R**2)
    span = np.ptp(d.z)/2
    s = (d.z-np.mean(d.z))/span
    z = legvander(s,5)
    dz = z[:,:5] @ legder(np.eye(6),axis=0)
    dx,dy = -4*x*b,-4*y*b
    def centered(f):
        return f-base*np.bincount(j,d.area*f)[j]/d.flux
    profile = b*(1+.4*r2)*U
    base = profile*(d.flux/np.bincount(j,d.area*profile))[j]
    baseline = np.column_stack((d.slope,np.ones(len(x))))*base[:,None]
    cols, axial_map = [], []
    width = 0
    def add(disk, poly, new=True):
        nonlocal width
        cols.append(disk)
        if new:
            width += poly.shape[1]
        axial_map.append((width-poly.shape[1],width,poly))
    # Stream functions allow circulation with no longitudinal signature.
    for i,k in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
        m = x**i*y**k
        mx = i*x**max(i-1,0)*y**k
        my = k*x**i*y**max(k-1,0)
        flow = np.column_stack((dy*m+b*b*my,-dx*m-b*b*mx,np.zeros_like(x)))
        add(flow*(U*R/.0032)[:,None],z)
    # Planar displacement potentials link axial redistribution and lateral flow.
    for i,k in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
        m = x**i*y**k
        for axis,dm in enumerate((i*x**max(i-1,0)*y**k,k*x**i*y**max(k-1,0))):
            axial = centered(-U*((dx,dy)[axis]*m+b*b*dm))
            vec = np.column_stack((d.slope,np.ones(len(x))))*axial[:,None]
            add(vec,z)
            lateral = np.zeros_like(vec)
            lateral[:,axis] = U*R/span*b*b*m
            add(lateral,dz,new=False)
    radial = centered(U*b*r2**2)
    add(np.column_stack((d.slope,np.ones(len(x))))*radial[:,None],z[:,:3])

    # Factor the design into per-section disk modes and axial coefficients.
    # Accumulate small local Gram matrices before coupling the sections.
    K = len(d.z)
    keep = np.flatnonzero(~d.wall)
    order = keep[np.argsort(j[keep])].reshape(K,-1)
    disk = np.stack(cols,axis=2)[order].reshape(K,-1,len(cols))
    T = np.zeros((K,len(cols),width))
    for index,(a,b,poly) in enumerate(axial_map):
        T[:,index,a:b] = poly
    normalized = disk/np.repeat(U[order],3,axis=1)[:,:,None]
    normal = normalized.transpose(0,2,1)@normalized
    amp = np.sqrt(np.sum(T*(normal@T),axis=(0,1))/(3*len(j)))
    decay = np.resize([.13,.075,.046,.028,.014,.007],width)
    T *= decay/np.maximum(amp,1.e-5)
    return baseline, disk, T, order


def demix(d,corrected):
    periods = np.array([d.venc,d.high])[None,:]
    valid = np.isfinite(corrected[:,:,0])
    signal = np.nan_to_num(d.magnitude)*np.exp(1j*np.nan_to_num(corrected)*np.pi/periods[:,:,None])
    group = 2*d.slab[:,None]+np.arange(2)
    # The offset of the complex circle varies between slabs and encodings.
    bias = np.zeros(group.max()+1)
    for _ in range(6):
        f = np.clip(d.gain[:,None]+bias[group],.18,.98)
        diff = signal-1+f[:,:,None]
        length = np.maximum(abs(diff),1.e-8)
        residual = length-f[:,:,None]
        grad = 1-diff.real/length
        wt = valid[:,:,None]/(1+(residual/(2.5*d.sigma[:,None,None]))**4)
        def pool(values):
            return np.bincount(group.ravel(),values.sum(2).ravel())
        bias += pool(wt*grad*residual)/(pool(wt*grad**2)+1.)
    f = np.clip(d.gain[:,None]+bias[group],.18,.98)
    fluid = signal-1+f[:,:,None]
    radial = (abs(fluid)-f[:,:,None])/d.sigma[:,None,None]
    confidence = valid/(1+(np.sum(radial**2,axis=2)/15)**3)
    return np.angle(fluid)*periods[:,:,None]/np.pi, confidence, f, group, periods


def standalone(data, corrected):
    from scipy.linalg import solve
    d = data
    baseline,A,T,order = transport(d)
    y,conf,f,group,V = demix(d,corrected)
    noise = d.sigma[:,None]*V/(np.pi*f)
    scale = np.ones(group.max()+1)
    field = baseline
    K,_,p = T.shape
    At = A.transpose(0,2,1)
    Tflat = T.reshape(-1,p)
    # Linearize the gated observations around the current physical field.
    # Eliminate the small block of unknown stroke amplitudes at each step.
    for step,extra in enumerate([.22,.146,.092,.064,.043,.029,.016,.008,0.,0.,0.]):
        rate = scale[group]
        delta = y-rate[:,:,None]*(field@d.axes.T)[:,None,:]
        period = 2*V[:,:,None]
        delta -= period*np.rint(delta/period)
        var = noise**2 + extra**2
        dist = np.sum(delta**2,axis=2)/var
        weight = conf/(1+(dist/16)**3)/var
        if step<3:
            weight[:,1] *= 3
        obs = delta@d.axes + rate[:,:,None]*(field-baseline)[:,None,:]
        target = ((weight*rate)[:,:,None]*obs).sum(1)
        mass = (weight*rate**2).sum(1)
        gram0 = At@(np.repeat(mass[order],3,axis=1)[:,:,None]*A)
        gram = Tflat.T@(gram0@T).reshape(-1,p)
        rhs = Tflat.T@(At@target[order].reshape(K,-1,1)).ravel()
        def pool(x):
            return np.bincount(group.ravel(),x.ravel())
        cross = field[:,:,None]*(weight*rate)[:,None,:]
        Hk = T.transpose(0,2,1)@(At@cross[order].reshape(K,-1,2))
        H = np.zeros((len(scale),p))
        np.add.at(H,group[order[:,0]],Hk.transpose(0,2,1))
        diag = pool(weight*np.sum(field**2,axis=1)[:,None])+30
        g = pool(weight*np.sum(field[:,None,:]*obs,axis=2))+30*(1-scale)
        gram -= (H.T/diag)@H
        gram.flat[::p+1] += 1.
        coef = solve(gram,rhs-H.T@(g/diag),assume_a='pos',check_finite=False)
        scale = np.clip(scale+(g-H@coef)/diag,.75,1.25)
        field = baseline.copy()
        field[order] += (A@(T@coef)[:,:,None]).reshape(K,-1,3)
    return field@d.axes.T


def estimate(data):
    offset = background(data)
    u = standalone(data, data.measure-offset[:,None,:])
    return u, *diagnostics(data,u)
