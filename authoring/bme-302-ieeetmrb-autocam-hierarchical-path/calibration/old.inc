    def estimate(self, obs):
        from scipy.ndimage import gaussian_filter1d as smooth
        T,fix = obs['tool'],obs['fix']
        raw = np.column_stack((T[:,:3,3]+.033*T[:,:3,2],T[:,:3,1]))
        scale = np.array([.001]*3+[.018]*3)
        # Infer stream alignment from local consistency of registration residuals.
        t = np.arange(len(T))
        valid = np.flatnonzero(np.isfinite(fix[:,0]))
        if not len(valid):
            return raw
        d = np.arange(5)
        Y = fix[valid]/scale
        X = raw[np.maximum(valid[:,None]-d,0)]/scale
        Z = Y[:,None]-X
        reg = np.minimum(np.linalg.norm(Z,axis=2),14)
        lag = np.abs(valid[:,None]-valid)
        W = np.exp(-.5*(lag/4.)**2)
        delta0 = np.linalg.norm(Z[:,None]-Z[None,:],axis=3)
        # Compare local differences on both sides, excluding cross-boundary pairs.
        # For each possible split, accumulate only within-segment residuals.
        m = len(valid)
        diff = np.minimum(delta0,8)
        ww = np.triu(W,1)
        edge = (diff-3.5)*ww[:,:,None]
        penalty = .06*reg
        left = np.cumsum(edge.sum(0)+penalty,axis=0)
        right = np.cumsum((edge.sum(1)+penalty)[::-1],axis=0)[::-1]
        right = np.vstack((right[1:],np.zeros(5)))
        cost = left[:,:,None]+right[:,None,:] + 3*(d[:,None]!=d)
        idx,d1,d2 = np.unravel_index(np.argmin(cost),cost.shape)
        chosen = np.where(np.arange(m)<=idx,d1,d2)
        aligned = np.full_like(fix,np.nan)
        src = valid-chosen
        aligned[src[src>=0]] = fix[valid[src>=0]]
        fix = aligned
        delta = np.nan_to_num((fix-raw)/scale)
        good = np.isfinite(fix[:,0])[:,None].astype(float)
        def average(weights,width):
            return smooth(delta*weights,width,axis=0)/np.maximum(smooth(weights,width,axis=0),1e-14)
        # robust local drift model with linearly varying slope
        t = np.arange(len(T))
        win = np.exp(-.5*((t[:,None]-t)/4.0)**2)
        weights = good.copy()
        fit = average(good,4.)
        for i in range(5):
            d = np.linalg.norm(delta-fit,axis=1,keepdims=True)
            weights = good/(1+(d/(5 if i<2 else 4))**4)
            W = win * weights.T
            W /= W.sum(axis=1,keepdims=True).clip(1e-20)
            dt = t[None,:]-t[:,None]
            m = (W*dt).sum(1,keepdims=True)
            cov = W*(dt-m)
            fit = W@delta - m*(cov@delta)/((cov*dt).sum(1,keepdims=True)+.8)
        out = raw + fit*scale
        out[:,3:] /= np.linalg.norm(out[:,3:],axis=1,keepdims=True)
        return out
