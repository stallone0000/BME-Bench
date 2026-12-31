        # Robust multivariate smooth regression on refractory-adjusted traces.
        tissue = basis.max(0)>0
        design = np.column_stack((basis[:,tissue].T,np.ones(tissue.sum())))
        y = (paired[:,tissue] @ np.linalg.pinv(design).T)[:,:6]
        m = len(paired)
        out = []
        t = 25-2*np.arange(10)
        X = response.astype(float)
        gamma = np.mean([(.28+.72/(1+np.exp((np.sqrt(np.mean(X[:,:,:h]**2,axis=(1,2)))-k)/.039)))[:,None]
                         for h in range(3,9) for k in np.arange(.25,.531,.02)],axis=0)
        X *= gamma[:,:,None]
        # Smooth basis with a prior over peak timing, widths and rebound.
        grid = []
        for peak in np.arange(6.5,14,.5):
            for width in (1.6,2.4,3.2):
                h = np.exp(-.5*((t-peak)/width)**2)
                grid.append(h/h.sum()-.052*np.exp(-.5*((t-peak-8)/3.6)**2))
        mean = np.mean(grid,0)
        E = np.cov(np.array(grid).T)+np.outer(mean,mean)*.05+.0001*np.eye(10)
        F = .5*(E+np.outer(mean,mean))
        from scipy.linalg import block_diag
        penalty = .005*block_diag(np.linalg.inv(.49*E),np.linalg.inv(.09*F),np.linalg.inv(.09*F))
        prior = np.concatenate([.70*mean,.15*mean,.15*mean])
        for i in range(6):
            D = X[:,[i,(i-1)%6,(i+1)%6]].reshape(len(X),-1)
            A = D[:m]
            wt = np.ones(m)
            for cut in (.45,.30,.22,.18,.16,.14,.14,.14):
                G = (A.T*wt)@A+penalty
                beta = np.linalg.solve(G,(A.T*wt)@y[:,i]+penalty@prior)
                err = A@beta-y[:,i]
                lev = (A*np.linalg.solve(G,A.T).T).sum(1)*wt
                wt = 1/(1+(err/(cut*np.maximum(1-lev,.25)))**4)
            out.append(D[m:]@beta)
        return np.stack(out,axis=1).clip(-4,4)
