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
    q = idx[mask] + initial[mask]/h
    y = post[:,mask].T.copy()
    coeff = np.stack([spline_filter(i) for i in pre])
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
    for count, scale, length, budget in [(6,.08,10.,22),(15,.012,4.95,52)]:
        count = min(count, min(shape))
        basis = [idct(np.eye(n)[:count],axis=1,norm='ortho') for n in shape]
        adj = [b.T for b in basis]
        k = np.indices((count,)*3).transpose(1,2,3,0)*np.pi/(h*shape)
        k2 = (k*k).sum(-1)
        # Inverse spectral covariance of displacement and smooth receive-field drift.
        penalty = np.stack([.0006*(.0008+(length**2*k2)**6)]*3+
                           [.0008*(.006+(13**2*k2)**2)]*2)
        precon = 1/np.sqrt(.0006+penalty)
        start = np.zeros_like(precon)
        if spectrum is not None:
            n = spectrum.shape[-1]
            start[:,:n,:n,:n] = spectrum

        def objective(x):
            z = x.reshape(start.shape)*precon
            v = transform(z,basis)
            u = v[:,mask].T
            pos = np.ascontiguousarray(q+u[:,:3]/h)
            cubic(len(y), *shape, coeff, pos, buf)
            intensity = buf[:,:,0]
            gain = 1 + .04*u[:,3:]
            res = intensity*gain - y
            root = np.sqrt(1+(res/scale)**2)
            energy = scale**2*(root-1).sum()+.5*(penalty*z*z).sum()
            weights = res/root
            gradient = np.zeros((5,)+shape)
            gradient[:3,mask] = (np.einsum('ij,ijk->ik',weights*gain,buf[:,:,1:])/h).T
            gradient[3:,mask] = (.04*intensity*weights).T
            grad = (transform(gradient,adj)+penalty*z)*precon
            return energy, grad.ravel()

        ans = minimize(objective,(start/precon).ravel(),method='L-BFGS-B',jac=True,
                       options=dict(maxiter=budget,maxcor=7,ftol=1e-10))
        spectrum = ans.x.reshape(start.shape)*precon

    g = initial + np.moveaxis(transform(spectrum[:3],basis),0,-1)
    f = -g
    for _ in range(8):
        coords = np.moveaxis(idx+f/h,-1,0)
        f = -np.stack([map_coordinates(a,coords,order=1,mode='nearest')
                       for a in np.moveaxis(g,-1,0)],-1)
    return f, g
