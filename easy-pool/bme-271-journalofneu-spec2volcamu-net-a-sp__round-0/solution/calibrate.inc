        m = len(paired)
        s = len(basis)
        inside = basis.max(0)>0
        design = np.column_stack((basis[:,inside].T,np.ones(inside.sum())))
        y = (paired[:,inside]@np.linalg.pinv(design).T)[:,:s]
        lag = 25-2*np.arange(response.shape[2])
        # Profile over regional timing, dispersion and negative rebound.
        c,d,r = (v.reshape(-1,1) for v in np.meshgrid(np.arange(6,13.6,.25),
                           np.arange(1.4,3.61,.35),np.arange(0,.081,.04)))
        kernels = np.exp(-.5*((lag-c)/d)**2)
        kernels /= kernels.sum(1,keepdims=True)
        kernels -= r*np.exp(-.5*((lag-c-8)/3.7)**2)
        out = []
        traces = response.transpose(1,0,2).astype(float)
        # Joint contamination estimate from leave-one-out calibration residuals.
        flags = []
        for X,v in zip(traces,y.T):
            x = X[:m]
            P = x @ np.linalg.solve(x.T@x+.25*np.eye(x.shape[1]),x.T)
            flags.append((v-P@v)/(1-np.diag(P)).clip(.1))
        clean = 1/(1+(np.median(np.abs(flags),axis=0)/.23)**4)
        for X,v in zip(traces,y.T):
            design = X[:m]@kernels.T
            w = clean
            for j in range(5):
                den = w@(design**2)+.09
                gain = ((w*v)@design+.09)/den
                gain = gain.clip(.65,1.5)
                err = (design*gain-v[:,None])**2
                cost = w@err+.09*(gain-1)**2
                prob = np.exp((cost.min()-cost)/.014)
                beta = (prob*gain)@kernels/prob.sum()
                w = clean/(1+((X[:m]@beta-v)/(.32 if j==0 else .17))**2)
            out.append(X[m:]@beta)
        return np.stack(out,axis=1).clip(-4,4)
