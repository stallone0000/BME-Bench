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
        rr = np.clip(np.median(np.diff(r)), 50, 135)
        freq = np.arange(.05,.71,.05)
        arg = 2*np.pi*.01*t[:,None]*freq
        basis = np.column_stack([np.ones(len(z))*.30,
                  np.column_stack([np.sin(arg),np.cos(arg)])*
                  np.tile(.09/(1+(freq/.44)**18)**.5,2)])
        phase = np.arange(-26,50)
        ticks = r[:,None]+phase
        ok = (ticks>=0)&(ticks<len(z))
        # Check both ends of the contrast before forming the beat template.
        # With no reliable contrast, retain the common morphology prior.
        info = np.linalg.eigvalsh(normal)[:, 0]
        reliable = info >= .13
        out = np.zeros(len(r), dtype=bool)
        candidates = np.flatnonzero(r >= 9)
        peaks = r[candidates]
        usable = candidates[reliable[peaks] & reliable[peaks - 9]]
        if len(usable):
            peaks = r[usable]
            vec = raw[peaks] - raw[peaks - 9]
            out[usable] = np.linalg.norm(vec - np.median(vec, axis=0), axis=1) > .54

        def pulse(c,width):
            return np.exp(-.5*((phase-c)/width)**2)
        # Common subject morphology and beat-specific innovations have
        # different support, derivative energy and cross-cycle coherence.
        p = pulse(-15,3.1)
        q = pulse(.25,2.45)
        u = pulse(27+.14*(rr-85),6.6)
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
                components = [(2.6,.53*ect,.13*ect),
                              (5.1,.24*u,.055*u),
                              (2.5,.063*j,.018*j)]
            else:
                components = [(1.68,.46*q,.045*q),
                              (3.2,.078*p,.017*p),
                              (5.4,.2*u,.047*u),
                              (2.5,.065*j,.009*j)]
            for length,common,variation in components:
                # Localized basis for the reproducible part of each wave.
                active = phase[common>.004]
                if not active.size:
                    continue
                centers = np.arange(active.min()-length,active.max()+2*length,length)
                block = np.zeros((len(z),len(centers)))
                # Add overlapping tails instead of overwriting the earlier beat.
                values = common[cols,None]*np.exp(-((phase[cols,None]-centers)/length)**2)
                np.add.at(block, ix, values)
                b.append(block)
                env = np.zeros(len(z))
                np.add.at(env, ix, variation[cols])
                for k in range(len(cov)):
                    cov[k,:len(z)-k]+=np.exp(-.5*(k/length)**2)*env[k:]*env[:len(z)-k]
        quiet = reliable & (np.abs(lag) > 7).all(axis=1)
        delta = np.diff(raw, axis=0)[quiet[1:] & quiet[:-1]]
        sd = np.clip(np.median(abs(delta)) / .96, .018, .065) if len(delta) else .035
        # Missing channels and spatial inconsistency increase uncertainty.
        # A missing axis is especially damaging in the precordial gaps.
        observed = (valid.sum(axis=1) >= 3) & (info > .002)
        var = sd**2 * (1+.08*(~valid).sum(1)+.34/np.maximum(info,.002))
        var[info<.13] += (.13-info[info<.13])**2*3
        var += .35*np.maximum(0,np.sum(weight*(z-raw@h.T)**2,axis=1)/np.maximum(weight.sum(1),.5)-.002)
        design = np.column_stack(b)
        # Restrict the likelihood to identifiable vectors. Isolate excluded
        # rows with unit diagonal and zero RHS to preserve band storage.
        system = cov.copy()
        for k, band in enumerate(system):
            n = len(z) - k
            band[:n] *= observed[:n] & observed[k:]
        system[0] += np.where(observed, var, 1.)
        full = np.column_stack([design, raw])
        full[~observed] = 0.
        # These short banded and dense operations cost less on one BLAS thread.
        with _blas.limit(limits=1, user_api="blas"):
            inv = solveh_banded(system, full, lower=True, check_finite=False)
            gram = design.T @ inv
            beta = solve(gram[:,:-3]+np.eye(design.shape[1]),gram[:,-3:],assume_a='pos')
            drift = basis@beta[:basis.shape[1]]
            innovations = inv[:,-3:] - inv[:,:-3]@beta
            # Condition the original covariance at all times, including gaps.
            # Remaining partial lead information enters in reconstruct().
            apparent = design @ beta
            for axis in range(3):
                apparent[:, axis] += dsbmv(len(cov)-1, 1., cov, innovations[:, axis], lower=1)
            return apparent, drift


from scipy.linalg import solveh_banded, solve
from scipy.linalg.blas import dsbmv
from threadpoolctl import ThreadpoolController

_blas = ThreadpoolController()
