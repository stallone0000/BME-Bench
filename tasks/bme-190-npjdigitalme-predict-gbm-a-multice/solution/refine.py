def refine(pre, post, h, initial, baseline, follow, centre, bounded=False):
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
    affine_field = initial
    # A weak cavity expansion prior anchors the unobservable tissue.
    cavity = idx[follow==4]
    radius_mm = (len(cavity)*h.prod()*.75/np.pi)**(1/3)
    # Smaller resections usually release less mass effect.
    expansion = np.interp(radius_mm,[8.,13.],[.15,.17])
    if len(cavity):
        r = (idx - cavity.mean(0))*h
        initial = initial + expansion*r*np.exp(-np.sum(r*r,-1,keepdims=True)/(2*18.**2))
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

    # A large surgical void removes central constraints. Increase spatial
    # regularity there and use the preoperative core to localize the bed.
    extent = np.clip((radius_mm-11)/5, 0.,1.)
    spectrum = None
    fine = (12,.023,8.+extent,85) if bounded else (12,.023,5.95+extent,57)
    for count, scale, length, budget in [(6,.085,10.,38), fine]:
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
            if bounded:
                v[5] = 4*np.tanh(v[5]/4)
            gradient = np.zeros_like(v)
            dp = np.zeros_like(pose)
            energy = loss(*shape,len(y),scale,h,centre,coeff,indices,y,pose,v,gradient,dp,pred)
            if bounded:
                gradient[5] *= 1-(v[5]/4)**2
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

            # Suppress positive, displaced ghost replicas in the same
            # coordinates as the readout dropout correction.
            residual = y-pred
            for plane in np.unique(planes):
                rows = planes==plane
                if rows.sum()<40 or np.median(residual[rows])<.033:
                    continue
                samples=indices[rows]
                best=None
                for shift in (-4,-3,3,4):
                    near=samples.copy()
                    near[:,1]=np.clip(near[:,1]+shift,0,shape[1]-1)
                    ref=post[(slice(None),*near.T)].T
                    factor=np.clip(np.sum(ref*residual[rows])/(np.sum(ref*ref)+1e-9),0,.18)
                    err=np.median(abs(residual[rows]-factor*ref))
                    if best is None or err<best[0]:
                        best=err,ref*factor
                if best[0]<.8*np.median(abs(residual[rows])):
                    y[rows]-=best[1]
            if extent>0:
                core = idx[(baseline==1)|(baseline==3)].mean(0)
                residual_map=transform(spectrum[:3],basis)
                bed = cavity.mean(0)
                shift = (initial+residual_map)[(slice(None),*np.rint(bed).astype(int))]
                updated = .6*bed + .4*(core-shift/h)
                centred = (idx-updated)*h
                new = .18*centred*np.exp(-np.sum(centred**2,-1,keepdims=True)/(2*18.5**2))
                old = expansion*r*np.exp(-np.sum(r**2,-1,keepdims=True)/(2*18.**2))
                initial = initial + extent*np.moveaxis(new-old,-1,0)
    # When residuals exceed the expected readout noise, reduce the freedom
    # to explain sharp signal compression by localized anatomical motion.
    if not bounded and ans.fun > len(y)*.0005:
        return refine(pre, post, h, affine_field, baseline, follow, centre, bounded=True)
    g = np.moveaxis(initial + transform(spectrum[:3],basis),0,-1)
    # Bound extrapolation beyond the skull, where there is no MRI support.
    g = np.clip(g,-16.,16.)
    f = -g
    for _ in range(8):
        coords = np.moveaxis(idx+f/h,-1,0)
        f = -np.stack([map_coordinates(a,coords,order=1,mode='nearest')
                       for a in np.moveaxis(g,-1,0)],-1)
    return f, g
