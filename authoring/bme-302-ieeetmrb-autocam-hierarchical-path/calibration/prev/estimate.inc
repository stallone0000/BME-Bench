    def estimate(self, obs):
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
        from scipy.linalg import solve
        visible = np.isfinite(fix[:,0])
        I = np.eye(len(raw))
        D = np.diff(I,axis=0)
        H = np.diff(D,axis=0)
        penalty = 105*H.T@H + .18*D.T@D + 1e-5*I
        weights = visible*1.
        for limit in (7,5,4,4,4,4):
            fit = solve(penalty+np.diag(weights),weights[:,None]*delta,assume_a='pos')
            err = np.linalg.norm(fit-delta,axis=1)
            weights = visible/(1+(err/limit)**5)
        out = raw + fit*scale
        # Suppress quantization noise above the motion band.
        from scipy.signal import savgol_filter
        out = savgol_filter(out,7 if len(out)>=7 else 5,4,axis=0)
        out[:,3:] /= np.linalg.norm(out[:,3:],axis=1,keepdims=True)
        return out
