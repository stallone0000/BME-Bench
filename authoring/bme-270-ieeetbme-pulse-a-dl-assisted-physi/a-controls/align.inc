    def restore(self, u, span, low, A, reference, points):
        if span == 0.0:
            return np.zeros_like(u)
        # Fit a global time scale, lag and voltage gain in torso space.
        from scipy.spatial.distance import cdist
        from scipy.optimize import least_squares
        from scipy.interpolate import CubicSpline
        from scipy.ndimage import gaussian_filter1d
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
        t = np.arange(u.shape[1])
        mid = t.mean()
        U,s,V = np.linalg.svd(A,full_matrices=False)
        B = s[:30,None]*V[:30]
        y = B@(span*u+low)
        target = gaussian_filter1d(y,2,axis=1)
        template = CubicSpline(t,gaussian_filter1d(B@reference,2,axis=1),axis=1)
        def grid(q):
            return np.clip((t-mid)*q[0]+mid+q[1],0,len(t)-1)
        def loss(q):
            return (q[2]*template(grid(q))-target).ravel()
        best = min((least_squares(loss,[s0,0,1],bounds=([.7,-18,.35],[1.4,18,1.8]),
                                 loss='soft_l1',f_scale=0.45) for s0 in [.87,1.,1.15]),key=lambda v:v.cost)
        q = best.x
        # Joint graph-correlated delay and voltage MAP via Gauss-Newton.
        # Each row of the two Jacobian blocks is a separable lead/time product.
        dist = cdist(points,points)
        vals,vecs = np.linalg.eigh(np.exp(-.5*(dist/16)**2))
        F = vecs[:,-60:]*np.sqrt(np.maximum(0,vals[-60:]))
        z = np.zeros(120)
        n = len(reference)
        def sample(z):
            v = (grid(q)+(F@z[:60])[:,None]).clip(0,len(t)-1.000001)
            idx = v.astype(int)
            row = np.arange(n)[:,None]
            amp = q[2]+.05*(F@z[60:])[:,None]
            f = reference[row,idx]*(1-(v-idx))+reference[row,idx+1]*(v-idx)
            return f*amp,f
        gram = B.T@B
        for width in [4,3,2,1.4,1]:
            x,f = sample(z)
            x = gaussian_filter1d(x,width,axis=1)
            f = gaussian_filter1d(f,width,axis=1)
            r = gaussian_filter1d(y,width,axis=1)-B@x
            J = (np.gradient(x,axis=1)/q[0],.05*f)
            normal = np.block([[F.T@(gram*(g@h.T))@F for h in J] for g in J])
            back = B.T@r
            rhs = np.concatenate([F.T@(g*back).sum(1) for g in J])
            alpha = .05
            dz = np.linalg.solve(normal+alpha*np.eye(120),rhs-alpha*z)
            def error(w):
                e = gaussian_filter1d(y-B@sample(w)[0],width,axis=1)
                return (e*e).sum()+alpha*w@w
            z = min((z+s*dz for s in (1.,.5,.25,0.)),key=error)
        return (sample(z)[0]-low)/span
