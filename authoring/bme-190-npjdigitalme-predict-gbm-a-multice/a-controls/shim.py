def refine(pre, post, h, initial, baseline, follow):
    import ctypes
    from pathlib import Path
    from scipy.ndimage import spline_filter, map_coordinates
    from scipy.optimize import minimize
    from scipy.fft import idct

    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api="blas")
    shape = pre.shape[1:]
    idx = np.indices(shape).transpose(1,2,3,0)
    mask = (post[0]>0) & (follow==0)
    # A weak cavity expansion prior anchors the unobservable tissue.
    cavity = idx[follow==4]
    if len(cavity):
        r = (idx - cavity.mean(0))*h
        initial = initial + .17*r*np.exp(-np.sum(r*r,-1,keepdims=True)/(2*18.**2))
    q = idx[mask] + initial[mask]/h + 6
    y = post[:,mask].T.copy()
    packets = idx[mask][:, [2,1]] % 4 + [0,4]
    planes = idx[mask][:,2]
    parity = np.array([1., -1.])
    # Normalize packet curvature relative to unit-norm spatial modes.
    step = 40. * np.sqrt(4/max(len(y), 1))
    shifts = np.zeros((8,4))
    coeff = np.stack([spline_filter(np.pad(i, 6, mode="edge"), mode="nearest") for i in pre])
    cubic = ctypes.CDLL(str(Path(__file__).with_name('interp.so'))).cubic
    ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    cubic.argtypes = [ctypes.c_int]*4+[ptr]*3
    cubic.restype = None
    buf = np.empty((len(y),2,4))

    # Tensor product synthesis and its transpose on the common physical box.
    def transform(v, maps):
        for axis, m in enumerate(maps,1):
            v = np.moveaxis(v,axis,-1) @ m
            v = np.moveaxis(v,-1,axis)
        return v

    spectrum = None
    for count, scale, length, budget in [(6,.08,10.,35),(13,.017,5.65,62)]:
        count = min(count, min(shape))
        basis = [idct(np.eye(n)[:count],axis=1,norm='ortho') for n in shape]
        adj = [b.T for b in basis]
        k = np.indices((count,)*3).transpose(1,2,3,0)*np.pi/(h*shape)
        k2 = (k*k).sum(-1)
        # Inverse spectral covariance of displacement and smooth receive-field drift.
        penalty = np.stack([.0006*(.0008+(length**2*k2)**6)]*3+
                           [.0008*(.006+(13**2*k2)**2)]*2+
                           [.0005*(.003+(6.2**2*k2)**5)])
        precon = 1/np.sqrt(.0006+penalty)
        # First harmonic along each axis, including cross terms and DC.
        precon[5][np.indices((count,)*3).max(0) > 1] = 0.
        start = np.zeros_like(precon)
        if spectrum is not None:
            n = spectrum.shape[-1]
            start[:,:n,:n,:n] = spectrum

        # Zero packet means distinguish scanner offsets from tissue motion.
        def center(a):
            v = a.reshape(2,4,4)
            return (v-v.mean(1,keepdims=True)).reshape(8,4)

        def objective(x):
            z = x[:-32].reshape(start.shape)*precon
            shift = center(x[-32:])*step
            delta = shift[packets]
            v = transform(z,basis)
            u = v[:,mask].T
            d = u[:,None,:3] + delta[:,:,:3]
            d[:,:,0] += u[:,5,None]*parity
            pos = np.ascontiguousarray(q[:,None,:]+d/h)
            cubic(len(y), *coeff.shape[1:], coeff, pos, buf)
            intensity = buf[:,:,0]
            profile = 1 + .04*u[:,3:5]
            shutter = 1 + .04*delta[:,:,3]
            gain = profile*shutter
            res = intensity*gain - y
            root = np.sqrt(1+(res/scale)**2)
            energy = scale**2*(root-1).sum()+.5*(penalty*z*z).sum()
            weights = res/root
            gradient = np.zeros((6,)+shape)
            geom = (weights*gain)[:,:,None]*buf[:,:,1:]/h
            gradient[:3,mask] = (geom[:,0]+geom[:,1]).T
            gradient[5,mask] = geom[:,0,0]-geom[:,1,0]
            photo = .04*intensity*weights
            gradient[3:5,mask] = (photo*shutter).T
            dp = np.stack([np.bincount(packets.ravel(), w.ravel(), minlength=8)
                           for w in (*np.moveaxis(geom,-1,0),photo*profile)], axis=1)
            grad = (transform(gradient,adj)+penalty*z)*precon
            return energy, np.r_[grad.ravel(), (center(dp)*step).ravel()]

        x0 = np.r_[(np.divide(start,precon,out=np.zeros_like(start),where=precon>0)).ravel(), (shifts/step).ravel()]
        ans = minimize(objective,x0,method='L-BFGS-B',jac=True,
                       options=dict(maxiter=budget,maxcor=7,ftol=1e-10))
        spectrum = ans.x[:-32].reshape(start.shape)*precon
        shifts = center(ans.x[-32:])*step
        if count == 6:
            # Estimate shared dropout on the readout planes after coarse alignment.
            objective(ans.x)
            pred = buf[:,:,0]*(1+.04*transform(spectrum[3:5],basis)[:,mask].T)
            pred *= 1+.04*shifts[packets,3]
            zz = np.repeat(planes,2)
            sel = (pred.ravel()>.25) & (pred.ravel()<.85)
            ratio = (y.ravel()[sel]/pred.ravel()[sel]).clip(.5,1.5)
            for plane in np.unique(planes):
                sample = ratio[zz[sel]==plane]
                if len(sample) > 100 and np.median(sample) < .925:
                    y[planes==plane] /= np.median(sample)

    g = initial + np.moveaxis(transform(spectrum[:3],basis),0,-1)
    g = np.clip(g,-20.,20.)
    f = -g
    for _ in range(8):
        coords = np.moveaxis(idx+f/h,-1,0)
        f = -np.stack([map_coordinates(a,coords,order=1,mode='nearest')
                       for a in np.moveaxis(g,-1,0)],-1)
    return f, g
