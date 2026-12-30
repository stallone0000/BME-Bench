def refine(pre, post, h, initial, baseline, follow, centre):
    from scipy.spatial.transform import Rotation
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
    # Undo the first-order slice response in the appropriate scan direction.
    y = post.astype(float)
    for m, rho in enumerate((.28,.34)):
        a = np.moveaxis(y[m],2-m,0)[::1-2*m]
        a[1:] -= rho*a[:-1].copy()
        a /= 1-rho
    y = np.ascontiguousarray(y[:,mask].T)
    indices = np.ascontiguousarray(idx[mask], dtype=np.int32)
    planes = indices[:,2]
    step = 37. * np.sqrt(4/max(len(y), 1))
    shifts = np.zeros((8,7))
    coeff = np.stack([spline_filter(np.pad(i, 6, mode="edge"), mode="nearest") for i in pre])
    loss = ctypes.CDLL(str(Path(__file__).with_name('interp.so'))).loss
    ptr = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    iptr = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    loss.argtypes = [ctypes.c_int]*4+[ctypes.c_double]+[ptr]*3+[iptr]+[ptr]*6
    loss.restype = ctypes.c_double
    pred = np.empty_like(y)
    initial = np.moveaxis(initial,-1,0)
    # Use the derivative of the packet rotation matrix in exponential coordinates.
    def pose_matrix(shift):
        w = shift[:,4:]/31
        perturb = 1e-5*np.eye(3)
        all_w = w[:,None,:] + np.vstack((np.zeros(3),perturb,-perturb))
        rot = Rotation.from_rotvec(all_w.reshape(-1,3)).as_matrix().reshape(8,7,9)
        return np.column_stack((shift[:,:3], .04*shift[:,3], rot[:,0])), (rot[:,1:4]-rot[:,4:])/(62e-5)

    # Tensor product synthesis and its transpose on the common physical box.
    def transform(v, maps):
        for axis, m in enumerate(maps,1):
            v = np.moveaxis(v,axis,-1) @ m
            v = np.moveaxis(v,-1,axis)
        return v

    spectrum = None
    for count, scale, length, budget in [(6,.085,10.,38),(12,.023,5.95,57)]:
        count = min(count, min(shape))
        basis = [idct(np.eye(n)[:count],axis=1,norm='ortho') for n in shape]
        adj = [b.T for b in basis]
        k = np.indices((count,)*3).transpose(1,2,3,0)*np.pi/(h*shape)
        k2 = (k*k).sum(-1)
        # Inverse spectral covariance of displacement and smooth receive-field drift.
        penalty = np.stack([.0006*(.0008+(length**2*k2)**6)]*3+
                           [.0008*(.006+(13**2*k2)**2)]*2+
                           [.0005*(.003+(6.0**2*k2)**5)])
        precon = 1/np.sqrt(.0006+penalty)
        precon[5] = 1/np.sqrt(.001 + .10*k[...,0]**2 + penalty[5])
        start = np.zeros_like(precon)
        if spectrum is not None:
            n = spectrum.shape[-1]
            start[:,:n,:n,:n] = spectrum

        # Zero packet means distinguish scanner offsets from tissue motion.
        def center(a):
            v = a.reshape(2,4,7)
            return (v-v.mean(1,keepdims=True)).reshape(8,7)

        def objective(x):
            z = x[:-56].reshape(start.shape)*precon
            shift = center(x[-56:])*step
            pose, deriv = pose_matrix(shift)
            v = np.ascontiguousarray(transform(z,basis))
            v[:3] += initial
            gradient = np.zeros_like(v)
            dp = np.zeros_like(pose)
            energy = loss(*shape,len(y),scale,h,centre,coeff,indices,y,pose,v,gradient,dp,pred)
            energy += .5*(penalty*z*z).sum()
            dw = np.einsum('ijk,ik->ij',deriv,dp[:,4:])
            ds = np.column_stack((dp[:,:3],.04*dp[:,3],dw))
            grad = (transform(gradient,adj)+penalty*z)*precon
            return energy, np.r_[grad.ravel(), (center(ds)*step).ravel()]

        x0 = np.r_[(start/precon).ravel(), (shifts/step).ravel()]
        ans = minimize(objective,x0,method='L-BFGS-B',jac=True,
                       options=dict(maxiter=budget,maxcor=7,ftol=1e-10))
        spectrum = ans.x[:-56].reshape(start.shape)*precon
        shifts = center(ans.x[-56:])*step
        if count == 6:
            # Estimate shared dropout on the readout planes after coarse alignment.
            objective(ans.x)
            zz = np.repeat(planes,2)
            sel = (pred.ravel()>.25) & (pred.ravel()<.85)
            ratio = (y.ravel()[sel]/pred.ravel()[sel]).clip(.5,1.5)
            for plane in np.unique(planes):
                sample = ratio[zz[sel]==plane]
                if len(sample) > 100 and np.median(sample) < .925:
                    y[planes==plane] /= np.median(sample)

    g = np.moveaxis(initial + transform(spectrum[:3],basis),0,-1)
    g = np.clip(g,-20.,20.)
    f = -g
    for _ in range(8):
        coords = np.moveaxis(idx+f/h,-1,0)
        f = -np.stack([map_coordinates(a,coords,order=1,mode='nearest')
                       for a in np.moveaxis(g,-1,0)],-1)
    return f, g
