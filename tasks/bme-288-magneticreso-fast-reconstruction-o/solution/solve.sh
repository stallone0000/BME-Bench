#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def estimate/,$d' datasets.py
cat >> datasets.py <<'PY'
    def estimate(self):
        s = self.scan
        nt,e = s['nav'].shape[:2]
        z = s['nav'].reshape(nt,e,-1).transpose(0,2,1)
        t = s['times']*2*np.pi
        # Eliminate the nuisance common phase by profiling over frequency.
        grid = np.arange(-64,65,2)
        profile = abs(z.reshape(-1,e) @ np.exp(-1j*t[:,None]*grid))
        init = grid[profile.argmax(-1)].reshape(nt,-1)
        quality = np.clip((np.median(abs(z),axis=2)-.12)/.5,0,1)**2
        quality *= np.clip((profile.max(-1).reshape(nt,-1)/(abs(z).sum(-1)+1e-7)-.58)*3,0,1)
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
            reg = np.diag([.002]*6+[pen]*len(centers))
            return np.linalg.solve(wt@low+reg,wt@value[...,None])[...,0]
        f = init
        for width,pen in [(20,4),(7,1),(4,.22)]:
            coef = smooth(init,quality/(1+((init-f)/width)**2),pen)
            f = coef @ low.T
        # Local circular fit, redescending echo influence and spatial shrinkage.
        for width,pen in [(1.1,.15),(.7,.08),(.48,.06),(.42,.055),(.4,.055)]:
            v = z*np.exp(-1j*f[:,:,None]*t)
            center = v.sum(-1,keepdims=True)
            for _ in range(2):
                err = np.angle(v*center.conj())
                w = abs(z)**2/(1+(err/width)**2)**2
                center = (v*w).sum(-1,keepdims=True)
            dt = t-(t*w).sum(-1,keepdims=True)/(1e-10+w.sum(-1,keepdims=True))
            info = (w*dt**2).sum(-1)
            delta = (w*dt*err).sum(-1)/(info+1e-6)
            coef = smooth(f+delta,np.minimum(info/.009,2),pen)
            f = coef @ low.T
        return np.clip((coef @ full.T).reshape(nt,n,n),-65,65)
PY
sed -i '/    # Return field/,$d' grogify.py
cat >> grogify.py <<'PY'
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
        ridge = .00055+scan['sigma']**2/var
        weight = (1/var)*np.exp(-(rho/10)**4)
        for start,stop,lo,hi in [(0,1,2,5),(1,2,1,5),(2,nro-2,0,5),(nro-2,nro-1,0,4),(nro-1,nro,0,3)]:
            m = slice(start,stop)
            h = slice(lo*n_coil,hi*n_coil)
            u = a[m,h]
            at = u.conj()[:,:,None]*weight[m,None,None]
            normal = gram[h,h]+ridge[m,None,None]*np.eye(u.shape[1])+at*u[:,None,:]
            rhs = cross[m,h]+at*b[m,None,:]
            coef = np.linalg.solve(normal,rhs)
            out[m,l,:,lo:hi,:] = coef.transpose(0,2,1).reshape(len(u),n_coil,hi-lo,n_coil)
    return field,out
PY
