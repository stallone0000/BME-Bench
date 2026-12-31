    def estimate(self,obs):
        from scipy.linalg import solve
        T,F = obs['tool'],obs['fix']
        kin = np.c_[T[:,:3,3]+.033*T[:,:3,2],T[:,:3,1]]
        scale = np.array([.001]*3+[.016]*3)
        # Fit the two clock segments via robust finite difference matching
        i = np.flatnonzero(np.isfinite(F[:,0]))
        if len(i)<4:
            return kin
        error = (F[i,None]-kin[np.maximum(i[:,None]-np.arange(5),0)])/scale
        J = np.minimum(np.linalg.norm(np.diff(error,axis=0),axis=2),11.)
        J += .14*np.minimum(np.linalg.norm(error[1:],axis=2),14)
        prefix = np.vstack([np.zeros(5),J.cumsum(0)])
        suffix = prefix[-1]-prefix
        k = np.argmin(prefix.min(1)+suffix.min(1))
        shift = np.where(np.arange(len(i))<=k,prefix[k].argmin(),suffix[k].argmin())
        source = i-shift
        ok = source>=0
        design = np.eye(len(kin))[source[ok]]
        data = (F[i[ok]]-kin[source[ok]])/scale
        # Robust penalized cubic smoothing spline on the encoder grid
        H = np.diff(np.eye(len(kin)),n=2,axis=0)
        penalty = 90*H.T@H + .0002*np.eye(len(kin))
        weights = np.ones(len(data))
        for _ in range(7):
            M = design.T*weights
            bias = solve(M@design+penalty,M@data,assume_a='pos')
            res = np.linalg.norm(data-design@bias,axis=1)
            weights = 1/(1+(res/4.8)**4)
        result = kin+scale*bias
        result[:,3:] /= np.linalg.norm(result[:,3:],axis=1,keepdims=True)
        return result
