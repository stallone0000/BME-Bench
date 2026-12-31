        h = self.field
        valid = np.isfinite(leads)
        z = np.nan_to_num(leads)
        weight = valid.astype(float)
        # Limit the effect of an isolated electrode even when several
        # other observations have been erased at the same time.
        for scale in [.16,.09,.061,.056,None]:
            normal = (weight @ (h[:,:,None]*h[:,None,:]).reshape(12,9)).reshape(-1,3,3)
            rhs = (weight*z)@h
            raw = np.linalg.solve(normal+np.eye(3)*.008, rhs[...,None])[...,0]
            if scale is not None:
                residual = z-raw@h.T
                weight = valid/(1+(residual/scale)**2)
        # Model a cycle as a sum of reproducible and varying components.
        # Fit the wander in the presence of these nuisance regressors, never
        # treating an elevated plateau as evidence for a changed zero point.
        t = np.arange(len(z))
        r = self.triggers
        lag = t[:,None]-r
        rr = np.median(np.diff(r))
        freq = np.arange(.05,.86,.05)
        arg = 2*np.pi*.01*t[:,None]*freq
        basis = np.column_stack([np.ones(len(z))*.09,
                  np.column_stack([np.sin(arg),np.cos(arg)])*
                  np.tile(.044/(1+(freq/.68)**10)**.5,2)])
        phase = np.arange(-26,50)
        from scipy.linalg import solveh_banded, solve
        ticks = r[:,None]+phase
        ok = (ticks>=0)&(ticks<len(z))
        vec = raw[r]-raw[r-9]
        out = np.linalg.norm(vec-np.median(vec,axis=0),axis=1)>.54
        def pulse(c,width):
            return np.exp(-.5*((phase-c)/width)**2)
        # Common subject morphology and beat-specific innovations have
        # different support, derivative energy and cross-cycle coherence.
        p = pulse(-17,3.1)
        q = pulse(.25,2.45)
        u = pulse(23+.20*(rr-85),7.9)
        j = pulse(11,3.3)
        ect = pulse(.3,3.6)
        b = [basis]
        cov = np.zeros((23,len(z)))
        for abnormal in (False,True):
            rows,cols = np.where(ok & (out==abnormal)[:,None])
            if not len(rows):
                continue
            ix = ticks[rows,cols]
            if abnormal:
                components = [(1.45,.53*ect,.158*ect),
                              (4.4,.24*u,.075*u),
                              (1.8,.063*j,.025*j)]
            else:
                components = [(1.18,.46*q,.068*q),
                              (3.1,.078*p,.023*p),
                              (4.9,.2*u,.062*u),
                              (1.75,.065*j,.012*j)]
            for length,common,variation in components:
                # Localized basis for the reproducible part of each wave.
                active = phase[common>.004]
                centers = np.arange(active.min()-length,active.max()+2*length,length)
                block = np.zeros((len(z),len(centers)))
                block[ix] = common[cols,None]*np.exp(-((phase[cols,None]-centers)/length)**2)
                b.append(block)
                env = np.zeros(len(z))
                env[ix] = variation[cols]
                for k in range(len(cov)):
                    cov[k,:len(z)-k]+=np.exp(-.5*(k/length)**2)*env[k:]*env[:len(z)-k]
        quiet = (np.abs(lag)>7).all(axis=1)
        sd = np.clip(np.median(abs(np.diff(raw,axis=0)[quiet[1:]]))/.96,.018,.065)
        # Missing channels and spatial inconsistency increase uncertainty.
        # A missing axis is especially damaging in the precordial gaps.
        info = np.maximum(np.linalg.eigvalsh(normal)[:,0],.002)
        var = sd**2 * (1+.08*(~valid).sum(1)+.34/info)
        var[info<.13] += (.13-info[info<.13])**2*3
        var += .35*np.maximum(0,np.sum(weight*(z-raw@h.T)**2,axis=1)/np.maximum(weight.sum(1),.5)-.002)
        cov[0]+=var
        design = np.column_stack(b)
        # Marginalize local variations before estimating the shared modes.
        full = np.column_stack([design,raw])
        inv = solveh_banded(cov,full,lower=True,check_finite=False)
        gram = design.T @ inv
        beta = solve(gram[:,:-3]+np.eye(design.shape[1]),gram[:,-3:],assume_a='pos')
        drift = basis@beta[:basis.shape[1]]
        innovations = inv[:,-3:] - inv[:,:-3]@beta
        return raw-var[:,None]*innovations, drift
