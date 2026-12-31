    # Robust multi-scale morphology and timing regression with leave-one-out
    # regularization and feature-set selection per response.
    from scipy.ndimage import gaussian_filter1d
    x = np.concatenate([cal,query])
    rr = np.vstack([rr, query_rr])
    n = len(x)
    x = x.transpose(0,2,1,3).reshape(-1,12,192)
    smooth = gaussian_filter1d(x,1.,axis=-1)
    base = .5*(smooth[:,:,23:30].mean(-1)+smooth[:,:,85:92].mean(-1))
    s = smooth-base[:,:,None]
    scale = np.sqrt((s[:,:,33:80]**2).mean((1,2))).clip(.1)
    s = s/scale[:,None,None]
    r = np.mean(s[:,:,46:67]**2,axis=1).argmax(1)+46
    def align(y,steps):
        return np.take_along_axis(y,r[:,None,None]+np.arange(*steps),axis=2)
    a = align(s,(-24,25))
    power = (a*a).mean(1)
    slope = np.diff(a,axis=2)
    def measures(p):
        t = np.arange(p.shape[1])
        c = np.cumsum(p,axis=1)/p.sum(1,keepdims=True).clip(1e-8)
        qs = []
        for level in [.05,.15,.25,.75,.85,.95]:
            j = (c>=level).argmax(1).clip(1)
            lo,hi = (arr[np.arange(len(j)),j] for arr in (np.roll(c,1,axis=1),c))
            qs.append(j+(level-lo)/(hi-lo).clip(1e-8))
        mu = np.sum(t*p,axis=1)/p.sum(1).clip(1e-8)
        sd = np.sqrt(((t-mu[:,None])**2*p).sum(1)/p.sum(1).clip(1e-8))
        return [sd,p.sum(1)/p.max(1).clip(1e-8)]+[qs[-i-1]-qs[i] for i in range(3)]
    widths = measures(power)+measures((slope*slope).mean(1))
    widths.append(np.sqrt(np.sum(a*a,(1,2))/np.sum(slope*slope,(1,2)).clip(1e-8)))
    ts = gaussian_filter1d(s,3.,axis=-1)
    t = align(ts,(30,120))
    t -= np.linspace(1,0,90)*t[:,:,:4].mean(2,keepdims=True)+np.linspace(0,1,90)*t[:,:,-4:].mean(2,keepdims=True)
    energy = np.sort(t*t,axis=1)[:,1:10].mean(1)
    times = [energy.argmax(1)+30]
    for exp in [1,2,4]:
        times.append(np.sum(energy**exp*np.arange(30,120),axis=1)/np.sum(energy**exp,axis=1).clip(1e-9))
    def robust(u):
        z = np.asarray(u).T.reshape(n,-1,len(u))
        return np.c_[np.median(z,axis=1),np.sort(z,axis=1)[:,1:-1].mean(1)]
    timing = np.c_[robust(times),np.median(rr,axis=1)]
    width = robust(widths)
    profile = np.median(power.reshape(n,5,-1),axis=1)
    profile /= profile.max(1,keepdims=True).clip(1e-6)
    tv = np.median(energy.reshape(n,5,-1),axis=1)
    tv /= tv.max(1,keepdims=True).clip(1e-6)
    def predict(y, blocks):
        m = len(y)
        best = np.inf
        for data in blocks:
            center = np.median(data[:m],axis=0)
            f = ((data-center)/np.median(abs(data[:m]-center),axis=0).clip(.0001)).clip(-5,5)
            f = f-f[:m].mean(0)
            u,s,v = np.linalg.svd(f[:m],full_matrices=False)
            for reg in [.5,3,15,60,240,900]:
                shrink = s/(s*s+reg)
                b = v.T@(shrink*(u.T@(y-y.mean())))
                err = abs(f[:m]@b+y.mean()-y)/(1-1/m-(u**2)@(s*shrink)).clip(.1)
                if err.mean() < best:
                    best = err.mean()
                    chosen = f,reg
        f,reg = chosen
        f = np.c_[np.ones(len(f)),f]
        w = np.ones(m)
        for _ in range(6):
            at = f[:m].T*w
            b = np.linalg.solve(at@f[:m]+np.diag([0]+[reg]*(f.shape[1]-1)),at@y)
            e = abs(f[:m]@b-y)
            w = np.minimum(1,2.1*np.median(e)/e.clip(1e-9))
        return f[m:]@b
    d,s = study.T
    diastole = predict(d,[width,profile,np.c_[width,profile]]).clip(48,276)
    fraction = predict(1-s/d,[timing,np.c_[timing,width],np.c_[timing,tv[:,::3]]]).clip(.14,.84)
    return np.c_[diastole,diastole*(1-fraction)]
