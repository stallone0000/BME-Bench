        from scipy.linalg import solve
        z=np.nan_to_num(leads)
        h=self.field
        obs=np.isfinite(leads)
        wt=obs.astype(float)
        for it in range(6):
            normal=(wt@(h[:,:,None]*h[:,None,:]).reshape(12,9)).reshape(-1,3,3)
            x=np.linalg.solve(normal+.008*np.eye(3),((wt*z)@h)[...,None])[...,0]
            residual=z-x@h.T
            if it==0:
                floor=np.clip(np.nanmedian(abs(leads-x@h.T),axis=0)/.6745,.018,.08)
            # Geman-McClure style weighting with a graduated scale
            wt=obs/(1+(residual/(floor*max(1.9,4-it)))**2)
        # Robust continuous low frequency regression on TP and PR intervals
        t=np.arange(len(x))
        rr=np.median(np.diff(self.triggers))
        k=t[:,None]-self.triggers
        before=np.min(np.where(k<0,-k,1000),axis=1)
        after=np.min(np.where(k>=0,k,1000),axis=1)
        tp=(before>25)&(after>max(36,42+.24*(rr-85)))
        pr=(before>=7)&(before<=10)&(after>39)
        good = np.linalg.eigvalsh(normal)[:,0] > .06
        reliability = good * (tp + pr*.88)
        # Damped Fourier series protects endpoints and avoids spline overshoot
        freq=np.arange(1,20)/20
        basis=np.column_stack([np.ones(len(t)),np.cos(np.pi*(t[:,None]+.5)*freq*2/100)])
        reg=np.diag(np.r_[.06,.4+.9*(freq/.62)**6+16*(freq/.8)**14])
        w=reliability.copy()
        for _ in range(4):
            coeff=solve((basis.T*w)@basis+reg,(basis.T*w)@x,assume_a='pos')
            drift=basis@coeff
            e=np.mean((x-drift)**2,axis=1)
            w=reliability/np.sqrt(1+e/.0025)
        # A phase-matched median supplies prior information in a lead outage.
        # Keep constraints from the surviving channels in the spatial update.
        if good.any() and not good.all():
            heart = x - drift
            missing = t[~good]
            phase = k[missing, np.argmin(abs(k[missing]),axis=1)]
            peers = phase[:,None] + self.triggers
            inside = (peers>=0) & (peers<len(x))
            peers = peers.clip(0,len(x)-1)
            use = inside & good[peers]
            prior = np.stack([np.interp(missing,t[good],col[good]) for col in heart.T],axis=1)
            rows = use.any(axis=1)
            if rows.any():
                prior[rows] = np.nanmedian(np.where(use[rows,:,None],heart[peers[rows]],np.nan),axis=1)
            target = prior + drift[missing]
            w = obs[missing]/(1+((z[missing]-target@h.T)/.12)**2)
            a = (w@(h[:,:,None]*h[:,None,:]).reshape(12,9)).reshape(-1,3,3)
            rhs = (w*z[missing])@h + .5*target
            x[missing] = np.linalg.solve(a+.5*np.eye(3),rhs[...,None])[...,0]
        return x,drift
