#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate/i from threadpoolctl import threadpool_limits\n\n@threadpool_limits.wrap(limits=1, user_api="blas")' grogify.py
sed -i '/^    def estimate/,$d' datasets.py
cat >> datasets.py <<'PY'
    def estimate(self):
        s = self.scan
        nt,e = s['nav'].shape[:2]
        z = s['nav'].reshape(nt,e,-1).transpose(0,2,1)
        t = s['times']*2*np.pi
        # Pool polarity-invariant coherences across overlapping spatial patches.
        from scipy.ndimage import gaussian_filter
        grid = np.arange(-65,66,1.)
        flat = z.reshape(-1,e)
        waves = np.exp(-1j*t[:,None]*grid)
        score = sum(abs(flat[:,k::2] @ waves[k::2])**2 for k in (0,1))
        m = s["nav"].shape[-1]
        score = (score - abs(flat**2).sum(1,keepdims=True)).reshape(nt,m,m,-1)
        global_peak = grid[score.sum((1,2)).argmax(-1)]
        local = gaussian_filter(score,(0,1.35,1.35,0)).reshape(nt,m*m,-1)
        search = abs(grid-global_peak[:,None]) < 16
        init = grid[(np.where(search[:,None],local,-np.inf)).argmax(-1)]
        observed = (z!=0).sum(-1)
        amp = abs(z).sum(-1)/np.maximum(1,observed)
        quality = np.clip((amp-.14)/.43,0,1)**2
        xy = s['xy']*2
        centers = np.stack(np.meshgrid(*[np.linspace(-.8,.8,7)]*2),-1).reshape(-1,2)
        x,y = xy.reshape(-1,2).T
        basis = np.stack([np.ones_like(x),x,y,x*x,y*y,x*y],1)
        atoms = np.exp(-((xy.reshape(-1,1,2)-centers)**2).sum(-1)/(.205**2*2))
        n = len(xy)
        full = np.column_stack([basis,atoms])
        low = full.reshape(n,n,-1)[::2,::2].reshape(-1,full.shape[1])
        def smooth(value,w,pen):
            wt = low.T[None]*w[:,None]
            reg = np.diag([.0004]*6+[pen]*len(centers))
            return np.linalg.solve(wt@low+reg,wt@value[...,None])[...,0]
        init = np.where(local.max(-1)>.005,init,global_peak[:,None])
        f = init
        for width,pen in [(20,4),(7,1),(4,.22)]:
            coef = smooth(init,quality/(1+((init-f)/width)**2),pen)
            f = coef @ low.T
        # Infer a shared odd-echo ramp on each shot while updating B0.
        odd = np.arange(e)%2
        spatial = low[:,:3]
        phi = None

        for width,pen in [(.85,.21),(.64,.10),(.49,.065),(.46,.045),(.45,.045),(.45,.045)]:
            v = z*np.exp(-1j*f[:,:,None]*t)
            pair = v[:,:,1::2].sum(-1)*v[:,:,::2].sum(-1).conj()
            if phi is None:
                phi = np.angle(pair.sum(-1,keepdims=True))
            for _ in range(2):
                err = np.angle(pair*np.exp(-1j*phi))
                w = quality*np.where(observed==5,1.,.45)/(1+(err/(width*1.35))**2)**2
                wt = spatial.T*w[:,None]
                fit = np.linalg.solve(wt@spatial+1e-6*np.eye(3),wt@(phi+err)[...,None])
                phi = fit[...,0]@spatial.T
            v *= np.exp(-1j*phi[:,:,None]*odd)
            center = v.sum(-1,keepdims=True)
            for _ in range(3):
                err = np.angle(v*center.conj())
                scale = width*np.clip(.54/(amp[:,:,None]+.01),.7,1.7)
                w = abs(z)**1.5/(1+(err/scale)**4)
                center = (v*w).sum(-1,keepdims=True)
            dt = t-(t*w).sum(-1,keepdims=True)/(1e-10+w.sum(-1,keepdims=True))
            info = (w*dt**2).sum(-1)
            delta = (w*dt*err).sum(-1)/(info+1e-6)
            coef = smooth(f+delta,np.minimum(info/.012,2)*np.clip((amp-.13)/.19,0,1),pen)
            f = coef @ low.T
        # Remove scan-common curvature from the shot-by-shot fitting problem.
        # Changes of offset and first order are left completely free.
        support = np.clip((abs(s["scout"]).ravel()-.065)*3,0,1)
        lin = full[:,:3]
        affine = np.linalg.solve((lin.T*support)@lin+1e-7*np.eye(3),
                                 (lin.T*support)@full)
        residual = full-lin@affine
        # Circular errors on the sparse pairs still constrain the eddy
        # current term after sharing the non-affine field.
        shared = np.median(coef@residual.T,axis=0)
        bg = coef@affine.T
        common = shared.reshape(n,n)[::2,::2].ravel()
        # For polarity, use all opposite-polarity differences.
        ia = np.repeat([0,2,4],2)
        ib = np.tile([1,3],3)
        dt = t[ib]-t[ia]
        pairs = z[:,:,ib]*z[:,:,ia].conj()
        for _ in range(6):
            f = bg@spatial.T+common
            err = np.angle(pairs*np.exp(-1j*(f[:,:,None]*dt+phi[:,:,None])))
            w = abs(pairs)/(1+(err/.53)**4)*quality[:,:,None]
            design = np.concatenate([spatial[:,None,:]*dt[None,:,None],
                                     np.repeat(spatial[:,None,:],len(dt),axis=1)],axis=-1).reshape(-1,6)
            wt = design.T*w.reshape(nt,1,-1)
            step = np.linalg.solve(wt@design+1e-5*np.eye(6),wt@err.reshape(nt,-1,1))[...,0]
            bg += step[:,:3]
            phi += step[:,3:]@spatial.T
        navfield = bg@lin.T+shared
        return self.unfold(navfield,phi,lin,spatial)

    def unfold(self,navfield,phi,lin,spatial):
        # Packed pilot, [shots, echo, folded sites, channels].
        s = self.scan
        nt,c,m,_ = s['pilot'].shape
        h = m*m//2
        n = m*2
        y = s['pilot'].reshape(nt,c,2,h).transpose(0,2,3,1).copy()
        sens = s['moving'][:,:,::2,::2].reshape(nt,c,2,h).transpose(0,3,1,2)
        present = (y!=0).astype(float)
        gains = np.ones((nt,1,1,c),complex)
        w = present
        tau = s['delay'][:,None]*2*np.pi
        nominal = navfield.reshape(nt,n,n)[:,::2,::2].reshape(nt,-1)
        pred = phi + tau*nominal
        model = np.stack([sens,sens*[1,-1]],axis=1)
        drift = np.zeros((nt,3))
        def fit(a,y,w):
            # Two complex unknowns per folded site.
            mat = a*gains[...,None]
            adj = mat.conj().swapaxes(-1,-2)*w[...,None,:]
            H = adj@mat+np.eye(2)*.001
            b = (adj@y[...,None])[...,0]
            det = H[...,0,0]*H[...,1,1]-H[...,0,1]*H[...,1,0]
            return (b*H.diagonal(axis1=-2,axis2=-1)[...,::-1]-
                    b[...,::-1]*H[...,[0,1],[1,0]])/det[...,None]
        def update(x,scale):
            nonlocal w,gains
            num = np.sum(w*x.conj()*y,axis=(1,2),keepdims=True)
            den = np.sum(w*abs(x)**2,axis=(1,2),keepdims=True)
            log = np.log((num+.001)/(den+.001))
            gains = np.exp(log-log.mean(-1,keepdims=True))
            w = present/(1+(abs(y-x*gains)/scale)**4)
        for k in range(15):
            u = fit(model,y,w)
            update((model@u[...,None])[...,0],max(.087,.29*.79**k))
        # Infer the transient navigator bias from independent pilot phases.
        def flat(u):
            return u.transpose(0,2,1).reshape(nt,-1)
        rel = flat(u[:,1]*u[:,0].conj())*np.exp(-1j*pred)
        amp = np.minimum(abs(rel),1.)*np.min(present[...,0],axis=1).reshape(nt,1,h).repeat(2,axis=1).reshape(nt,-1)
        for scale in [2.,.75,.42,.32]:
            err = np.angle(rel*np.exp(-1j*(drift@spatial.T)))
            wt = spatial.T[None]*(amp/(1+(err/scale)**4))[:,None]
            drift += np.linalg.solve(wt@spatial+np.eye(3)*1e-5,wt@err[...,None])[...,0]
        # Jointly fit both echoes with one magnetization and bounded decay.
        attenuation = np.clip(abs(u[:,1])/(abs(u[:,0])+.01),.68,.94)
        for k in range(10):
            phase = (pred+drift@spatial.T).reshape(nt,2,h).transpose(0,2,1)
            second = model[:,1]*(attenuation*np.exp(1j*phase))[:,:,None,:]
            combined = np.concatenate([model[:,0],second],axis=2)
            def pack(a):
                return a.transpose(0,2,1,3).reshape(nt,h,2*c)
            a = combined*np.tile(gains[:,0],(1,1,2))[...,None]
            adj = a.conj().swapaxes(-1,-2)*pack(w)[...,None,:]
            mag = np.linalg.solve(adj@a+.001*np.eye(2),adj@pack(y)[...,None])
            x = (combined@mag)[...,0].reshape(nt,h,2,c).transpose(0,2,1,3)
            update(x,.08 if k<4 else .072)
            # Projected score for bias, using residuals on both echoes.
            residual = (y-x*gains)*w
            q = model[:,0]*mag[...,0][:,:,None,:]*gains[:,0,...,None]
            z = second*mag[...,0][:,:,None,:]*gains[:,0,...,None]
            g = flat(((z.conj()*residual[:,1,:,:,None]-q.conj()*residual[:,0,:,:,None]).imag).sum(2))
            power = flat((abs(z)**2*w[:,1,:,:,None]+abs(q)**2*w[:,0,:,:,None]).sum(2))
            H = (spatial.T[None]*power[:,None])@spatial
            drift += 1.7*np.linalg.solve(H+1e-5*np.eye(3),(g@spatial)[...,None])[...,0]
        self.gain = gains[:,0,0]
        return np.clip((navfield+(drift@lin.T)/tau).reshape(nt,n,n),-65,65)
PY
sed -i '/    # Return field/,$d' grogify.py
cat >> grogify.py <<'PY'
    gain = data.gain
    out = np.zeros((nro,nshots,n_coil,num_inputs,n_coil),complex)
    valid = np.flatnonzero(abs(scan['scout']).ravel()>.045)
    r = data.grd[valid]
    scout = scan['scout'].ravel()[valid]
    coord = scan['xy'][0,:,0]
    row,col = np.unravel_index(valid,scan['scout'].shape)
    def waves(q):
        z = np.exp(2j*np.pi*q[...,None]*coord)
        return z[:,0,col] * z[:,1,row]
    power = abs(scout)**1.35
    power /= power.sum()
    for l in range(nshots):
        mid = nro//2
        source, target = data.pairs(l,mid,valid,field)
        source *= gain[l]
        ofs = data.src_vecs[:,l,2].astype(float)
        base = source.reshape(len(r),-1)*np.exp(2j*np.pi*(r@ofs[mid]))[:,None]
        adj = base.conj().T*power
        gram = adj @ base
        loc = scan['targets'][:,l].astype(float)
        phase = np.exp(-2j*np.pi*scan['dwell'][l]*(np.arange(nro)-mid)[:,None]*field[l].ravel()[valid])
        shift = waves(ofs)*phase
        cross = (adj @ (shift.T[:,:,None]*target[:,None,:]).reshape(len(r),-1)).reshape(-1,nro,n_coil).transpose(1,0,2)
        plane = waves(-loc)*scout/nro
        a = (plane*shift.conj()) @ base
        b = plane @ target
        rho = np.linalg.norm(loc,axis=1)
        var = .014+.12/(1+(rho/6)**3)
        ridge = .00045+scan['sigma']**2/var
        weight = (1/var)*np.exp(-(rho/10)**4)
        d = np.arange(num_inputs)
        ar = scan['beta'][l]**np.maximum(0,d[:,None]-d)
        noise = np.kron(ar*ar.conj().T,scan['cov']).T
        for start,stop,lo,hi in [(0,1,2,5),(1,2,1,5),(2,nro-2,0,5),(nro-2,nro-1,0,4),(nro-1,nro,0,3)]:
            m = slice(start,stop)
            h = slice(lo*n_coil,hi*n_coil)
            u = a[m,h]
            at = u.conj()[:,:,None]*weight[m,None,None]
            normal = gram[h,h]+ridge[m,None,None]*(noise[h,h]+.14*np.eye(u.shape[1]))+at*u[:,None,:]
            rhs = cross[m,h]+at*b[m,None,:]
            coef = np.linalg.solve(normal,rhs)
            v = np.sum((noise[h,h]@coef)*coef.conj(),axis=(1,2)).real/n_coil
            scale = np.maximum(1,np.maximum(np.sqrt(v)/1.09999,abs(coef).max((1,2))/4.99))
            out[m,l,:,lo:hi,:] = (coef/scale[:,None,None]).transpose(0,2,1).reshape(len(u),n_coil,hi-lo,n_coil)
    return field,out
PY
