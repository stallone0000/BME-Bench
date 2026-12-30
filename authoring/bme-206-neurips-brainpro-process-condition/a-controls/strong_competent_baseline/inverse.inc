    # Extension point
    def adjoint(self, channel_idx, region_idx):
        fine = self.fine_grade_spatial_filters.detach().numpy()
        coarse = self.coarse_grade_spatial_filters.detach().numpy()
        idx = region_idx.numpy()
        fields = fine[channel_idx.numpy()-1].copy()
        keep = idx > 0
        groups = idx[keep]
        fields[keep] += coarse[groups-1]/np.bincount(groups)[groups,None]
        return fields

    def _start(self, fields):
        # Frame-invariant pilot and bases for both possible integer delays.
        t = np.arange(20)
        lag = t[None,:] - np.arange(3)[:,None]
        self._pilot = 22*np.cos(np.pi*.5*lag) + 18*np.sin(np.pi*.8*lag)
        high = np.cos(np.pi/20*(t[:,None]+.5)*np.arange(8,20))/np.sqrt(10)
        probe = self._pilot @ high
        pair = np.stack((probe[:2],probe[1:]))
        self._basis = high, pair, np.linalg.pinv(pair)
        c = len(fields)
        self._tap = np.zeros((c,3))
        self._var = np.ones(c)
        self._h = np.column_stack((fields,np.ones(c)))
        # State at the boundary: two source and common-mode vectors plus
        # current electrode offsets, including those of silent electrodes.
        self._mu = np.zeros(c+18)
        self._cov = np.diag(np.r_[np.full(18,1.e-8),np.full(c,1024.)])
        self._prior = np.ix_(np.r_[:18,198:198+c],np.r_[:18,198:198+c])
        self._diag = np.arange(18,198)
        self._slots = np.arange(20)
        self._offset = np.arange(198,198+c)

    def _calibrate(self, i, eeg, noise):
        high, pair, dual = self._basis
        y = eeg@high
        ab = y@dual
        err = np.sum((y-ab@pair)**2,axis=-1)
        score = err + 2200*np.sum(np.minimum(ab,0)**2,axis=2)
        score += 2500*(ab.sum(2)-ab.sum(2).clip(.65,1.35))**2
        pick = score.argmin(0)
        row = np.arange(len(i))
        raw = np.zeros((len(i),3))
        raw[row[:,None],pick[:,None]+np.arange(2)] = ab[pick,row]
        raw = raw.clip(0,1.35)
        total = raw.sum(1)
        raw *= (total.clip(.64,1.36)/np.maximum(total,.01))[:,None]
        chi = score[pick,row]/(10*(noise**2+.36))
        quality = 1/(1+(chi/3.1)**6)
        # Treat a credible but displaced pilot as a resynchronization.
        old = self._tap[i]
        self._var += .00016
        p = self._var[i]
        r = (noise**2+.4)/7000
        jump = (np.sum((raw-old)**2,axis=1)>31*(p+r)) | (p>.2)
        p = np.where(jump,1.,p)
        alpha = p/(p+r)
        tap = old + alpha[:,None]*(raw-old)
        return tap, quality, alpha*r

    def _system(self, dynamics):
        from scipy.linalg import inv
        a,b,q = (np.column_stack((v.T, np.full(20,last)))
                 for v,last in zip(dynamics,(1.85,-.855,.85)))
        # Only the lower triangle is consumed. The old source samples
        # are variables here, but already emitted outputs never change.
        n = 198+len(self._h)
        mat = np.zeros((n,n))
        vec = np.zeros(n)
        prior = inv(self._cov,check_finite=False)
        mat[self._prior] = prior
        vec[self._prior[0].ravel()] = prior@self._mu
        d = self._diag
        a,b,w = a.ravel(),b.ravel(),q.ravel()**-2
        mat[d,d] += w
        mat[d-9,d-9] += w*a*a
        mat[d-18,d-18] += w*b*b
        mat[d,d-9] -= w*a
        mat[d,d-18] -= w*b
        mat[d-9,d-18] += w*a*b
        return mat,vec

    def _solve(self, base, i, y, tap, weight):
        from scipy.linalg import cho_factor,cho_solve
        mat,vec = (v.copy() for v in base)
        h = self._h[i]
        # Insert the cross-products of the three delayed observation blocks.
        rows = mat[:198,:198].reshape(22,9,22,9)
        cross = mat[198:,:198].reshape(-1,22,9)
        rhs = vec[:198].reshape(22,9)
        for k in range(3):
            wh = h * (weight*tap[:,k])[:,None]
            idx = self._slots+2-k
            for l in range(k,3):
                rows[idx,:,idx+k-l,:] += wh.T@(tap[:,l,None]*h)
            cross[i[:,None],idx] += wh[:,None,:]
            rhs[idx] += y.T@wh
        mat[self._offset[i],self._offset[i]] += 20*weight
        vec[self._offset[i]] += weight*y.sum(1)
        factor = cho_factor(np.asfortranarray(mat),lower=True,overwrite_a=True,check_finite=False)
        sol = cho_solve(factor,vec,check_finite=False)
        return sol, factor[0][180:,180:]

    def recover(self, eeg, visible, fields, dynamics, sigma):
        from scipy.linalg import cho_solve
        if not hasattr(self,'_mu'):
            self._start(fields)
        i = np.flatnonzero(visible[:,0])
        noise = sigma[i]
        tap,quality,variance = self._calibrate(i,eeg[i],noise)
        y = eeg[i]-tap@self._pilot
        base = self._system(dynamics)
        weight = quality/noise**2
        sol,root = self._solve(base,i,y,tap,weight)
        signal = self._h[i]@sol[:198].reshape(22,9).T
        residual = y-sol[198+i,None]
        for k in range(3):
            residual -= tap[:,k,None]*signal[:,2-k:22-k]
        bad = np.mean(residual**2,axis=1)/(noise**2+.12)
        prob = 1/(1+(bad/2.7)**5)
        if np.any((1-prob)*quality>.03):
            sol,root = self._solve(base,i,y,tap,weight*prob)
        good = quality*prob>.7
        self._var[i[good]] = variance[good]
        self._tap[i[good]] = tap[good]
        # The trailing Cholesky block factors the marginal precision.
        self._mu = sol[180:].copy()
        self._cov = cho_solve((root,True),np.eye(len(root)),check_finite=False)
        # Keep the full AR posterior and a scalar filter for each electrode.
        # This assumes channel polarizations independent at frame boundaries.
        v = self._cov.diagonal()[18:].copy()
        self._cov[18:] = 0.
        self._cov[:,18:] = 0.
        self._cov[18:,18:] = np.diag(v)
        self._mu[18:] *= .999
        self._cov[18:] *= .999
        self._cov[:,18:] *= .999
        self._cov[18:,18:].flat[::len(fields)+1] += .72**2
        return sol[18:198].reshape(20,9)[:,:8].T.copy()
