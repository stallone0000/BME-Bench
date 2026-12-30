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
        decay = np.exp(-t/8.) @ high
        high -= np.outer(high@decay,decay)/(decay@decay)
        probe = self._pilot @ high
        pair = np.stack((probe[:2],probe[1:]))
        self._basis = high, pair, np.linalg.pinv(pair)
        c = len(fields)
        self._tap = np.zeros((c,3))
        self._var = np.ones(c)
        self._h = np.column_stack((fields,np.ones(c)))
        # State at the boundary: two source and common-mode vectors plus
        # current electrode offsets, including those of silent electrodes.
        self._mu = np.zeros(c+21)
        self._cov = np.diag(np.r_[np.full(18,1.e-8),np.full(c,1024.),np.full(3,1.e-8)])
        self._prior = np.ix_(np.r_[:18,198:201+c],np.r_[:18,198:201+c])
        self._diag = np.arange(18,198)
        self._slots = np.arange(20)
        self._offset = np.arange(198,198+c)
        self._decay = np.exp(-t/8.)
        pulse = np.r_[0.,0.,np.sin(np.pi*np.arange(18)/17)**2,0.,0.]
        self._pulse = np.stack([pulse[k:k+20] for k in (2,1,0)])
        self._last = None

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
        chi = score[pick,row]/(9*(noise**2+.55))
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
        n = 204+len(self._h)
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
        gain = tap.sum(1)
        bridge = gain[:,None]*self.front_end[3][i]
        # Delayed neural and reference voltages share three buffer taps.
        rows = mat[:198,:198].reshape(22,9,22,9)
        cross = mat[198:-6,:198].reshape(-1,22,9)
        motion = mat[-3:,:198].reshape(3,22,9)
        shape = tap@self._pulse
        pattern = self._polar[i]
        rebound = mat[-6:-3,:198].reshape(3,22,9)
        rhs = vec[:198].reshape(22,9)
        for k in range(3):
            wh = h * (weight*tap[:,k])[:,None]
            idx = self._slots+2-k
            for l in range(k,3):
                rows[idx,:,idx+k-l,:] += wh.T@(tap[:,l,None]*h)
            cross[i[:,None],idx] += (gain[:,None]*wh)[:,None,:]
            motion[:,2-k:22-k] += (bridge.T@wh)[:,None,:]*self._decay[None,:,None]
            rebound[:,2-k:22-k] += (pattern.T@(shape[:,:,None]*wh[:,None,:]).reshape(len(i),-1)).reshape(3,20,9)
            rhs[idx] += y.T@wh
        mat[-6:-3,self._offset[i]] += pattern.T*(weight*gain*shape.sum(1))
        mat[-6:-3,-6:-3] += (pattern.T*(weight*(shape**2).sum(1)))@pattern
        mat[-3:,-6:-3] += (bridge.T*(weight*(shape@self._decay)))@pattern
        vec[-6:-3] += pattern.T@(weight*(y*shape).sum(1))
        # Both the residual DC and the fast mechanical signal see the gain.
        mat[self._offset[i],self._offset[i]] += 20*weight*gain**2
        mat[-3:,self._offset[i]] += bridge.T*(weight*gain*self._decay.sum())
        mat[-3:,-3:] += (bridge.T*weight)@bridge*(self._decay@self._decay)
        mat[-3:,-3:] += np.eye(3)*self.front_end[-1]**-2
        vec[-3:] += bridge.T@(weight*(y@self._decay))
        vec[self._offset[i]] += weight*gain*y.sum(1)
        root = cho_factor(mat.T,lower=False,overwrite_a=True,check_finite=False)
        return cho_solve(root,vec,check_finite=False),root[0]

    def _advance(self, sol, root):
        from scipy.linalg import solve_triangular
        _,_,rate,_,polar,sd = self.front_end
        c = len(rate)
        # Project the joint posterior through the DC servo and the
        # polarization response, including lanes with no received samples.
        step = np.zeros((21+c,len(sol)))
        step[:18,180:198] = np.eye(18)
        step[18:-3,18:198].reshape(c,20,9)[:] = (-rate[:,None]*self._h/20)[:,None,:]
        step[18:-3,198:-6] = np.diag(1-rate)
        step[18:-3,-6:-3] = -rate[:,None]*self._polar*self._pulse[0].mean()
        step[-3:,-6:-3] = .48*np.eye(3)
        step[-3:,-3:] = np.eye(3)
        self._mu = step@sol
        u = solve_triangular(root,step.T,trans='T',check_finite=False)
        self._cov = u.T@u
        self._cov[18:-3,18:-3].flat[::c+1] += .79**2
        self._cov[-3:,-3:] += .55**2*np.eye(3)

    def recover(self, eeg, visible, fields, dynamics, sigma):
        if not hasattr(self,'_mu'):
            import scipy.linalg
            from threadpoolctl import ThreadpoolController
            self._pool = ThreadpoolController()
            self._start(fields)
        # Keep tiny factorizations local to one core. Restore pool settings
        # before returning control to the caller.
        with self._pool.limit(limits=1,user_api="blas"):
            return self._frame(eeg,visible,fields,dynamics,sigma)

    def _frame(self,eeg,visible,fields,dynamics,sigma):
        neg, frac = self.front_end[:2]
        self._h[:,:8] = fields-frac[:,None]*fields[neg]
        polar = self.front_end[4]
        self._polar = polar-frac[:,None]*polar[neg]
        i = np.flatnonzero(visible[:,0])
        noise = sigma[i]
        tap,quality,variance = self._calibrate(i,eeg[i],noise)
        y = eeg[i]-tap@self._pilot
        base = self._system(dynamics)
        weight = quality/noise**2
        sol,root = self._solve(base,i,y,tap,weight)
        signal = self._h[i]@sol[:198].reshape(22,9).T
        offset = sol[198+i,None]+(self.front_end[3][i]@sol[-3:])[:,None]*self._decay
        residual = y-tap.sum(1)[:,None]*offset
        for k in range(3):
            residual -= tap[:,k,None]*signal[:,2-k:22-k]
        residual -= (self._polar[i]@sol[-6:-3])[:,None]*(tap@self._pulse)
        bad = np.mean(residual**2,axis=1)/(noise**2+.25)
        prob = 1/(1+(bad/3.7)**5)
        if np.any((1-prob)*quality>.03):
            sol,root = self._solve(base,i,y,tap,weight*prob)
        good = quality*prob>.7
        self._var[i[good]] = variance[good]
        self._tap[i[good]] = tap[good]
        self._advance(sol,root)
        block = sol[18:198].reshape(20,9)[:,:8].T.copy()
        if self._last is not None:
            block += (self._last-sol[9:17])[:,None]*np.exp(-self._slots/3.)
        self._last = block[:,-1].copy()
        return block
