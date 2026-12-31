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
        return np.clip((coef @ full.T).reshape(nt,n,n),-65,65)
PY
sed -i '/    # Return field/,$d' grogify.py
cat >> grogify.py <<'PY'
    # Recover channel drift with a free complex magnetization for each pilot
    # location. Downweight spikes and correct for channel leverage.
    p = scan['pilot'].reshape(nshots,n_coil,-1)
    maps = scan['moving'][:,:,::2,::2].reshape(p.shape)
    gain = np.ones((nshots,n_coil,1),complex)
    w = np.ones_like(p.real)
    for scale in [.18,.115,.08,.07,.07,.07,.07,.07,.07,.07,.07,.07]:
        a = maps*gain
        den = (w*abs(a)**2).sum(1,keepdims=True)+1e-10
        mag = (w*a.conj()*p).sum(1,keepdims=True)/den
        resid = abs(p-a*mag)/np.sqrt(np.maximum(.1,1-w*abs(a)**2/den))
        w = 1/(1+(resid/scale)**4)
        pred = maps*mag
        update = ((w*pred.conj()*p).sum(-1,keepdims=True)+.002)/(
            (w*abs(pred)**2).sum(-1,keepdims=True)+.002)
        gain = update/np.exp(np.log(update).mean(1,keepdims=True))
    noise = np.kron(np.eye(num_inputs),scan["cov"].T)
    out = np.zeros((nro,nshots,n_coil,num_inputs,n_coil),complex)
    valid = np.flatnonzero(abs(scan['scout']).ravel()>.045)
    r = data.grd[valid]
    scout = scan['scout'].ravel()[valid]
    # Separable Fourier response on the regular spatial lattice.
    coord = scan['xy'][0,:,0]
    row,col = np.unravel_index(valid,scan['scout'].shape)
    def waves(q):
        z = np.exp(2j*np.pi*q[...,None]*coord)
        return z[:,0,col] * z[:,1,row]
    power = abs(scout)**1.35
    power /= power.sum()
    for l in range(nshots):
        # A common source Gram matrix for each readout. Use a principal
        # submatrix for truncated neighborhoods at either end.
        mid = nro//2
        source, target = data.pairs(l,mid,valid,field)
        source *= gain[l,:,0]
        ofs = data.src_vecs[:,l,2].astype(float)
        base = source.reshape(len(r),-1)*np.exp(2j*np.pi*(r@ofs[mid]))[:,None]
        adj = base.conj().T*power
        gram = adj @ base
        loc = scan['targets'][:,l].astype(float)
        shift = waves(ofs)
        cross = (adj @ (shift.T[:,:,None]*target[:,None,:]).reshape(len(r),-1)).reshape(-1,nro,n_coil).transpose(1,0,2)
        # Preserve coherent structures predicted by the independent scout.
        plane = waves(-loc)*scout/nro
        a = (plane*shift.conj()) @ base
        b = plane @ target
        rho = np.linalg.norm(loc,axis=1)
        var = .014+.12/(1+(rho/6)**3)
        ridge = .00045+scan['sigma']**2/var
        weight = (1/var)*np.exp(-(rho/10)**4)
        for start,stop,lo,hi in [(0,1,2,5),(1,2,1,5),(2,nro-2,0,5),(nro-2,nro-1,0,4),(nro-1,nro,0,3)]:
            m = slice(start,stop)
            h = slice(lo*n_coil,hi*n_coil)
            u = a[m,h]
            at = u.conj()[:,:,None]*weight[m,None,None]
            normal = gram[h,h]+ridge[m,None,None]*(noise[h,h]+.14*np.eye(u.shape[1]))+at*u[:,None,:]
            rhs = cross[m,h]+at*b[m,None,:]
            coef = np.linalg.solve(normal,rhs)
            out[m,l,:,lo:hi,:] = coef.transpose(0,2,1).reshape(len(u),n_coil,hi-lo,n_coil)
    return field,out
PY
