    @staticmethod
    def align(p, w, d):
        import numpy as np
        from scipy.signal import find_peaks
        h = p['h']
        n = len(d)
        a,b,c = np.maximum(d,0),1-abs(d),np.maximum(-d,0)

        def forward(x):
            y = np.array([np.convolve(u,v)[:n] for u,v in zip(x,h)])
            out = a*np.roll(y,1,1)+b*y+c*np.roll(y,-1,1)
            out[:,[0,-1]]=0.
            return out

        def adjoint(y):
            y = y.copy()
            y[:,[0,-1]]=0.
            r = np.roll(a*y,-1,1)+b*y+np.roll(c*y,1,1)
            return np.array([np.convolve(u[::-1],v)[:n][::-1] for u,v in zip(r,h)])

        x = np.zeros_like(w)
        y = x
        for it in range(30):
            lap = 2*y-np.roll(y,1,1)-np.roll(y,-1,1)
            grad = adjoint(forward(y)-w)+.042*lap+.013*y+.008
            prev,x = x,(y-.59*grad).clip(0,1.3)
            y = x+(x-prev)*(it/(it+3))
        envelope = np.linalg.norm(x,axis=0)
        centers = find_peaks(envelope,height=.39,prominence=.085,distance=4)[0]
        if not len(centers):
            return x
        # Joint Gauss-Newton with banded overlap of neighbouring responses.
        from scipy.linalg import solveh_banded
        offsets = np.arange(-10,23)
        grid = centers[:,None]+offsets
        idx = grid.clip(0,n-1)
        active = (grid>0)&(grid<n-1)
        amps = x[:,centers].T.copy()
        shift = np.zeros(len(centers))
        width = np.full_like(shift,1.65)
        k = len(centers)
        # A pulse can only affect a short interval on the recording clock.
        L = len(offsets)
        taps = offsets[:,None]-offsets[None,:]
        def conv(delta):
            q = taps+delta
            return h[:,q.clip(0,12)]*((q>=0)&(q<=12))
        filters = [conv(i) for i in (-1,0,1)]
        def design():
            u = offsets-shift[:,None]
            scale = width[:,None]*np.where(u<0,.84,1.2)
            t = u/scale
            f = np.exp(-.5*t*t)
            basis = np.stack([f,f*t/scale,f*t*t/width[:,None]],axis=1)
            flat = basis.reshape(-1,L).T.copy()
            resp = sum((filt@flat).reshape(4,L,k,3).transpose(2,0,1,3)*coeff[idx][:,None,:,None]
                       for filt,coeff in zip(filters,[a,b,c]))
            resp *= active[:,None,:,None]
            deriv = np.zeros((k,4,L,6))
            for ch in range(4):
                deriv[:,ch,:,ch] = resp[:,ch,:,0]
            deriv[:,:,:,4:] = amps[:,:,None,None]*resp[:,:,:,1:]
            return f,resp[:,:,:,0],deriv
        def scatter(v):
            return np.array([np.bincount(idx.ravel(),weights=row.ravel(),minlength=n)
                             for row in v.transpose(1,0,2)])
        for it in range(7):
            f,response,J = design()
            r = w-scatter(response*amps[:,:,None])
            j = J.reshape(k,-1,6)
            jt = j.transpose(0,2,1)
            grad = (jt@r[:,idx].transpose(1,0,2).reshape(k,-1,1))[:,:,0]
            diag = jt@j
            penalty = .015 if it<2 else .002
            diag += np.eye(6)*penalty
            diag[:,5,5]+=.009
            grad[:,5]+=.009*(1.73-width)
            if it>=2:
                patterns = p['vowels']
                match = np.argmax(amps@(patterns/np.linalg.norm(patterns,axis=1,keepdims=True)).T,axis=1)
                ref = patterns[match]
                level = (ref*amps).sum(1)/(ref*ref).sum(1)
                target = ref*level[:,None]
                diff = target-amps
                pr = .002/(.002+(.08*target)**2+.25*diff**2)
                grad[:,:4]+=pr*diff
                diag[:,np.arange(4),np.arange(4)]+=pr
            # Couple adjacent atoms in a symmetric band matrix.
            ab = np.zeros((24,6*k))
            row,col = np.tril_indices(6)
            ab[row-col,6*np.arange(k)[:,None]+col]=diag[:,row,col]
            row,col = np.indices((6,6)).reshape(2,-1)
            for gap in range(1,min(4,k)):
                delta = centers[gap:]-centers[:-gap]
                for dist in np.unique(delta[delta<22]):
                    ii = np.flatnonzero(delta==dist)
                    left = J[ii,:,dist:].reshape(len(ii),-1,6)
                    right = J[ii+gap,:,:-dist].reshape(len(ii),-1,6)
                    prod = right.transpose(0,2,1)@left
                    ab[6*gap+row-col,6*ii[:,None]+col]=prod.reshape(len(ii),36)
            try:
                step = solveh_banded(ab,grad.ravel(),lower=True).reshape(k,6)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(diag,grad[:,:,None])[:,:,0]*.45
            amps = (amps+step[:,:4]).clip(0,1.25)
            shift = (shift+step[:,4].clip(-.72,.72)).clip(-2.1,2.1)
            width = (width+step[:,5].clip(-.6,.6)).clip(1.,2.4)
        f = design()[0]
        estimate = scatter(amps[:,:,None]*f[:,None,:]*active[:,None,:])
        # Keep nonparametric support for merged or atypical syllables.
        err = np.linalg.norm(forward(estimate)-w,axis=0)
        from scipy.ndimage import maximum_filter1d
        alpha = np.roll(maximum_filter1d(err,9),-4)
        alpha = ((alpha-.16)*5).clip(.05,1.)
        return (alpha*x+(1-alpha)*estimate).clip(0,1.3)
