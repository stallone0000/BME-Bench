from pathlib import Path
p=Path('solution/solve.sh')
s=Path(p).read_text()
s=s[:s.index('        # Eliminate')]+'''        # Pool polarity-invariant coherences across overlapping spatial patches.
        from scipy.ndimage import gaussian_filter
        grid = np.arange(-65,66,1.)
        flat = z.reshape(-1,e)
        waves = np.exp(-1j*t[:,None]*grid)
        score = sum(abs(flat[:,k::2] @ waves[k::2])**2 for k in (0,1))
        m = s["nav"].shape[-1]
        score = score.reshape(nt,m,m,-1)
        global_peak = grid[score.sum((1,2)).argmax(-1)]
        local = gaussian_filter(score,(0,1.35,1.35,0)).reshape(nt,m*m,-1)
        search = abs(grid-global_peak[:,None]) < 16
        init = grid[(local*search[:,None]).argmax(-1)]
        quality = np.clip((np.median(abs(z),axis=2)-.125)/.43,0,1)**2
'''+s[s.index("        xy ="):]
s=s.replace('reg = np.diag([.002]*6','reg = np.diag([.0004]*6')
s=s[:s.index('        # Local circular')]+'''        # Infer a shared odd-echo ramp on each shot while updating B0.
        odd = np.arange(e)%2
        spatial = low[:,:3]
        phi = None
        amp = np.median(abs(z),axis=-1)
        for width,pen in [(.85,.21),(.64,.10),(.49,.065),(.46,.045),(.45,.045),(.45,.045)]:
            v = z*np.exp(-1j*f[:,:,None]*t)
            pair = v[:,:,1::2].sum(-1)*v[:,:,::2].sum(-1).conj()
            if phi is None:
                phi = np.angle(pair.sum(-1,keepdims=True))
            for _ in range(2):
                err = np.angle(pair*np.exp(-1j*phi))
                w = quality/(1+(err/(width*1.35))**2)**2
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
'''+s[s.index('        return np.clip'):]
s=s.replace('    out = np.zeros','''    # Recover channel drift with a free complex magnetization for each pilot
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
    out = np.zeros''')
s=s.replace('        ofs =','        source *= gain[l,:,0]\n        ofs =')
s=s.replace('ridge = .00055','ridge = .00045').replace('*np.eye(u.shape[1])','*(noise[h,h]+.14*np.eye(u.shape[1]))')
s=s.replace('    return field,out','    return field,out')
p.write_text(s)
