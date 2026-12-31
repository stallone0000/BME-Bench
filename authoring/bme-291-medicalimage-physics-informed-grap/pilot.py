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
    s = (d.z[j]-np.mean(d.z))/span
    z = legvander(s,5)
    dz = z[:,:5] @ legder(np.eye(6),axis=0)
    dx,dy = -4*x*b,-4*y*b
    def centered(f):
        return f-base*np.bincount(j,d.area*f)[j]/d.flux
    profile = b*(1+.4*r2)*U
    base = profile*(d.flux/np.bincount(j,d.area*profile))[j]
    baseline = np.column_stack((d.slope,np.ones(len(x))))*base[:,None]
    cols = []
    # Stream functions allow circulation with no longitudinal signature.
    for i,k in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
        m = x**i*y**k
        mx = i*x**max(i-1,0)*y**k
        my = k*x**i*y**max(k-1,0)
        flow = np.column_stack((dy*m+b*b*my,-dx*m-b*b*mx,np.zeros_like(x)))
        cols.append(flow[:,:,None]*(U*R/.0032)[:,None,None]*z[:,None,:])
    # Planar displacement potentials link axial redistribution and lateral flow.
    for i,k in ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2)):
        m = x**i*y**k
        for axis,dm in enumerate((i*x**max(i-1,0)*y**k,k*x**i*y**max(k-1,0))):
            axial = centered(-U*((dx,dy)[axis]*m+b*b*dm))
            vec = np.column_stack((d.slope,np.ones(len(x))))*axial[:,None]
            val = vec[:,:,None]*z[:,None,:]
            val[:,axis] += (U*R/span*b*b*m)[:,None]*dz
            cols.append(val)
    radial = centered(U*b*r2**2)
    cols.append((np.column_stack((d.slope,np.ones(len(x))))*radial[:,None])[:,:,None]*z[:,None,:3])
    # Scale the prior by mode energy and longitudinal roughness.
    D = np.concatenate(cols,axis=2)
    amp = np.sqrt(np.mean((D/U[:,None,None])**2,axis=(0,1)))
    decay = np.tile([.13,.075,.046,.028,.014,.007],len(cols))[:D.shape[-1]]
    D *= decay/np.maximum(amp,1.e-5)
    return baseline, D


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


def reconstruct(data, corrected):
    from scipy.linalg import solve
    d = data
    baseline,D = transport(d)
    y,conf,f,group,V = demix(d,corrected)
    noise = d.sigma[:,None]*V/(np.pi*f)
    scale = np.ones(group.max()+1)
    field = baseline
    n,p = len(field),D.shape[2]
    A = D.reshape(n*3,p)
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
        gram = A.T@(mass[:,None,None]*D).reshape(n*3,p)
        rhs = A.T@target.ravel()
        def pool(x):
            return np.bincount(group.ravel(),x.ravel())
        cross = np.zeros((n,len(scale)))
        cross[np.arange(n)[:,None],group] = weight*rate
        H = cross.T@np.einsum('nik,ni->nk',D,field)
        diag = pool(weight*np.sum(field**2,axis=1)[:,None])+30
        g = pool(weight*np.sum(field[:,None,:]*obs,axis=2))+30*(1-scale)
        gram -= (H.T/diag)@H
        gram.flat[::p+1] += 1.
        coef = solve(gram,rhs-H.T@(g/diag),assume_a='pos',check_finite=False)
        scale = np.clip(scale+(g-H@coef)/diag,.75,1.25)
        field = baseline+(A@coef).reshape(n,3)
    return field@d.axes.T
