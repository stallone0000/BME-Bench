    @staticmethod
    def separate(p):
        import numpy as np
        from scipy.ndimage import gaussian_filter1d
        y, g, h, b, s = (p[k] for k in ('eeg','G','H','B','sigma'))
        base = p['valid'].T / s**2
        weight = base.copy()
        def regress(a, ridge, passes):
            nonlocal weight
            for i in range(passes):
                at = a.transpose(0,2,1) * weight[:,None]
                mat = at @ a + np.diag(ridge)
                fit = np.linalg.solve(mat, at @ y.T[:,:,None])
                err = ((a @ fit)[:,:,0]-y.T)/s
                weight = base / (1+(err/(3 if i else 4))**4)
            return fit[:,:,0].T

        a = np.column_stack([g,h,b])[None]
        z = regress(a, [7]*4+[22]*4+[.1]*3, 5)
        u,v = z[:4],z[4:8]
        def pool(x):
            return gaussian_filter1d(x.sum(0), 5.1)
        d = pool(u*v)/(pool(u*u)+.0001)
        d = np.clip(d,-1,1)
        for i in range(2):
            lead = g+d[:,None,None]*h
            a = np.concatenate([lead,np.broadcast_to(b,lead.shape[:2]+(3,))],axis=2)
            z = regress(a,[4]*4+[.05]*3, 3)
            if i==0:
                # Profile out local source strength and nuisance before refining drift.
                at = a.transpose(0,2,1)*weight[:,None]
                j = (h@z[:4]).T[:,:,None]
                j -= a@np.linalg.solve(at@a+.01*np.eye(7),at@j)
                j = j[:,:,0].T
                residual = y-(a@z.T[:,:,None])[:,:,0].T
                power = weight.T*j*j
                d = (pool(power*d+weight.T*j*residual)/(pool(power)+.1)).clip(-1,1)
        return z[:4],d
