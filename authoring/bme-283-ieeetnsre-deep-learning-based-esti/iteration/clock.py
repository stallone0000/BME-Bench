def synchronize(x, stamps, lab, forces):
    from scipy.linalg import solve
    t = np.arange(len(x))
    def smooth(obs):
        b = np.flatnonzero(np.isfinite(obs))
        y = obs[b]-b
        if len(b)<3:
            return t + (np.median(y).clip(-24,24) if len(y) else 0.)
        def design(q):
            return np.column_stack([np.ones(len(q))*4,(q-t.mean())/len(t)*5])
        def kernel(q):
            d = q[:,None]-b
            return design(q)@design(b).T + 2.4*np.exp(-.5*(d/118)**2)
        gram = kernel(b)
        w = np.ones(len(y))
        for i in range(6):
            a = solve(gram+np.diag(2.2/w),y,assume_a='pos')
            err = y-gram@a
            w = .05+.95/(1+(err/3.4)**4)
            # Common excursions on successive packet timestamps
            # are more suspicious than isolated residuals.
            if len(w)>5:
                avg = np.convolve(err,np.ones(3)/3,'valid')
                score = abs(avg)
                risk = np.maximum.reduce([np.pad(score,(j,2-j)) for j in range(3)])
                w *= .08+.92/(1+(risk/3.25)**6)
        knots = np.unique(np.r_[t[::8],t[-1]])
        drift = np.interp(t,knots,kernel(knots)@a)
        return t+drift.clip(-24,24)
    return np.stack([smooth(col) for col in stamps.T],axis=1)
def reconstruct(aligned, prior, lab, forces, lab_prior):
    from scipy.ndimage import gaussian_filter1d, median_filter

    def body(x):
        v = x[:,0]
        m = median_filter(v,size=(5,1))
        return m + np.clip(v-m,-np.array([.55,.3,.71,.15,.14,.16]),
                           np.array([.55,.3,.71,.15,.14,.16]))

    # Learn a separate noncausal transfer function for each force mode.
    def identify(cols, width, lags, y, penalty):
        def design(v):
            v = gaussian_filter1d(v[:,cols],width,axis=0)
            return np.column_stack([v[(np.arange(len(v))+d).clip(0,len(v)-1)] for d in lags])
        a = design(body(lab))[24:-24]
        b = design(body(aligned))
        y = y[24:-24]
        u,s = a.mean(0), a.std(0).clip(.03)
        a = (a-u)/s
        w = np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(y-y.mean()))
        return (b-u)/s@w+y.mean()
    total = identify([0,2,4],1.35,range(-12,13,2),forces.sum(1),2).clip(.57,1.5)
    share = identify([1,3,5],1.4,range(-12,13,2),forces[:,0]/forces.sum(1),1.8)
    p = prior[:,0]/prior.sum(1).clip(.5)
    # Locate high-confidence support changes from both sensing paths.
    approx = gaussian_filter1d(.78*share+.22*p,1)
    centers = np.where(np.diff(approx>.5))[0]
    # Map the field walk to step phase and infer its loading harmonics
    # from the calibration force plate.
    refshare = forces[:,0]/forces.sum(1)
    def phase(v):
        v = gaussian_filter1d(v, 3.)
        k = np.where(np.diff(v>.5))[0]
        if len(k)<3:
            return np.zeros(len(v)), k
        k = k+(.5-v[k])/(v[k+1]-v[k])
        loc = np.r_[k[0]-np.median(np.diff(k)),k,k[-1]+np.median(np.diff(k))]
        return np.interp(np.arange(len(v)),loc,np.arange(-1,len(k)+1)), k
    def basis(t):
        a = t[:,None]*2*np.pi*np.arange(1,5)
        return np.column_stack([np.cos(a),np.sin(a)])
    z, peaks = phase(refshare)
    f, knots = phase(approx)
    if len(peaks)>3 and len(knots)>3:
        labtotal = forces.sum(1)-1
        coefs = np.linalg.lstsq(basis(z), labtotal, rcond=None)[0]
        shape = basis(f)@coefs
        # Local amplitude and timing fit over each stride, with outlier rejection.
        a = np.c_[shape,np.gradient(shape)*3,np.ones(len(f))*.1]
        w = np.ones(len(a))
        for _ in range(3):
            def avg(v):
                return gaussian_filter1d(v,14,axis=0)
            mat = avg(w[:,None,None]*a[:,:,None]*a[:,None,:])
            y = avg(w[:,None]*a*(total-1)[:,None])
            pars = np.linalg.solve(mat+np.diag([.00003,.00025,.006]),y[...,None])[:,:,0]
            model = 1+(a*pars).sum(1)
            w = 1/(1+((total-model)/.052)**2)
        total = (.82*model+.18*gaussian_filter1d(total,2.5)).clip(.56,1.52)
    result = approx.clip(0,1)
    # Fit monotone transfers with variable duration and left/right timing.
    # Smooth shoulders impose zero loading rates at contact boundaries.
    grid = np.arange(-16,18)
    if centers.size:
        ids = centers[:,None]+grid
        valid = (ids>=0)&(ids<len(p))
        idx = ids.clip(0,len(p)-1)
        sign = np.where(approx[centers]>.5,-1.,1.)[:,None]
        hint = .5+sign*(p[idx]-.5)
        # Identify forward impulse responses, to avoid inverting noisy,
        # low-bandwidth pelvic signals at contact edges.
        columns = [1,3,5]
        target = body(lab)[:,columns]
        ref = forces[:,0]/forces.sum(1)-.5
        radius = 14
        A = np.lib.stride_tricks.sliding_window_view(ref,2*radius+1)
        B = target[radius:-radius]
        F = A-A.mean(0)
        H = np.linalg.solve(F.T@F+.08*np.eye(F.shape[1]),F.T@(B-B.mean(0)))
        bias = B.mean(0)-A.mean(0)@H
        sigma = (B-A@H-bias).std(0).clip(.023)
        # Table for a unit transfer and nearby Jacobians.
        rows = np.arange(-12,14)
        pos = centers[:,None]+rows
        ok = (pos>=0)&(pos<len(p))
        obs = body(aligned)[pos.clip(0,len(p)-1)][:,:,columns]
        obs = ((obs-bias)*sign[:,:,None]/sigma).reshape(len(centers),-1)
        ext = np.arange(-26,28)
        mat = np.zeros((len(ext),len(rows),3))
        for i in range(len(rows)):
            mat[i:i+len(H),i] = H/sigma
        mat = mat.reshape(len(ext),-1)
        basis = mat[10:-10]
        base = (mat[-10:].sum(0)-mat[:10].sum(0))*.5
        mid = np.full((len(centers),1),.5)
        dur = np.full_like(mid,15.)
        for _ in range(6):
            u = ((grid-mid)/dur+.5).clip(0,1)
            est = u*u*(3-2*u)
            jac = -6*u*(1-u)/dur
            js = jac*(u-.5)
            resid = obs - ((est-.5)@basis+base)
            w = np.repeat(ok,3,1)/(1+(resid/3.5)**2)
            jp = np.stack([jac@basis,js@basis],axis=1)
            # Retain foot cues when the prior agrees with the trajectory.
            wp = valid*.65/(.135**2+(hint-est)**2)
            jf = np.stack([jac,js],axis=1)
            def normal(j,w,e):
                jtw = j*w[:,None,:]
                return jtw@j.transpose(0,2,1), jtw@e[...,None]
            a,b = normal(jp,w,resid)
            c,d = normal(jf,wp,hint-est)
            step = np.linalg.solve(a+c+np.diag([.15,.016]),b+d)
            mid = (mid+step[:,0]).clip(-4,5)
            dur = (dur+step[:,1]).clip(7,29)
        u = ((grid-mid)/dur+.5).clip(0,1)
        fit = .5+sign*(u*u*(3-2*u)-.5)
        result[idx[valid]] = fit[valid]
        outside = np.ones(len(p),bool)
        outside[idx[valid]] = False
        outside[:16] = outside[-16:] = False
        result[outside] = np.round(result[outside])
    return total[:,None]*np.column_stack([result,1-result])-prior
