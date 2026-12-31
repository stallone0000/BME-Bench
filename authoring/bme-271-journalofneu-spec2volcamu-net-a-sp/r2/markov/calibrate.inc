        m = len(paired)
        inside = basis.max(0)>0
        design = np.column_stack((basis[:,inside].T,np.ones(inside.sum())))
        y = (paired[:,inside]@np.linalg.pinv(design).T)[:,:6]
        lag = 25-2*np.arange(10)
        c,d,r = (v.reshape(-1,1) for v in np.meshgrid(np.arange(6.5,13.6,.35),
                           np.arange(1.5,3.61,.5),np.arange(.02,.101,.04)))
        kernels = np.exp(-.5*((lag-c)/d)**2)
        kernels /= kernels.sum(1,keepdims=True)
        kernels -= r*np.exp(-.5*((lag-c-8)/3.7)**2)
        X = response.astype(float)
        # Candidate refractory histories share a subject-level strength.
        prior = np.stack([(.28+.72/(1+np.exp((np.sqrt(np.mean(X[:,:,:h]**2,axis=(1,2)))-k)/.039)))[:,None]
                         for h in range(3,9) for k in np.arange(.25,.531,.02)])
        # Obtain evidence for each network axis. The sign is not identifiable
        # in the EEG alone. High-variance early responses give weaker evidence.
        net = np.array([np.roll([1.,1.,1.,-1.,-1.,-1.],i) for i in range(3)])
        early = X[:,:,:4]
        ev = net@early.mean(2).T / 6
        residual = early[None,:,:,:]-net[:,None,:,None]*ev[:,:,None,None]
        var = .011+(residual**2).mean((2,3))*.14
        logits = np.clip(.16*ev/var,-4.,4.)
        emission = np.stack([-logits,logits],axis=-1)
        def messages(e):
            msg = np.zeros_like(e)
            logP = np.log([[.88,.12],[.12,.88]])
            for t in range(1,e.shape[1]):
                prev = e[:,t-1]+msg[:,t-1]
                msg[:,t] = np.logaddexp(prev[:,:1]+logP[0],prev[:,1:]+logP[1])
            return msg
        evidence = np.zeros(3)
        expectation = []
        for block in np.array_split(emission,3,axis=1):
            fwd = messages(block)
            sm = block+fwd+messages(block[:,::-1])[:,::-1]
            expectation.append(np.tanh(.5*(sm[:,:,1]-sm[:,:,0])))
            evidence += np.logaddexp.reduce((fwd+block)[:,-1],axis=1)
        state = np.concatenate(expectation,axis=1)[evidence.argmax()]
        # Competing vascular polarities must each explain a common history
        # and the same spatial distribution throughout the paired run.
        vascular = (1+np.array([-.48,.48])[:,None,None]*state[None,:,None])
        prior = (prior[:,None]*vascular[None]).reshape(-1,len(X),1)
        attenuation = prior.mean(0)
        # Work in retained amplitude. L is the drained/retained ratio.
        L = np.zeros((6,6))
        drives = np.zeros((len(X),6))
        idx = np.arange(6)
        traces = X[:m].transpose(1,0,2)@kernels.T
        def fit(w,z,atten,center):
            a = traces*atten.T[:,:,None]
            den = (w.T[:,None,:]@(a*a))[:,0]+.17
            cross = ((w*z).T[:,None,:]@a)[:,0]+.17*center[:,None]
            gains = (cross/den).clip(.36,1.12)
            cost = (w*z**2).sum(0)[:,None]+.17*center[:,None]**2+gains*(gains*den-2*cross)
            probs = np.exp((cost.min(1,keepdims=True)-cost)/.008)
            probs /= probs.sum(1,keepdims=True)
            return (probs*gains)@kernels, (probs*cost).sum()
        for j in range(10):
            mat = np.eye(6)+L
            resid = y-drives[:m]@mat
            cutoff = [.48,.29,.21,.16,.14][min(j,4)]
            robust = 1/(1+(resid/cutoff)**4)
            # Partial out all other territories, then use evidence from
            # both the local and downstream image channels for each drive.
            w = (robust@(mat.T**2)).clip(1.e-8)
            z = drives[:m]+((resid*robust)@mat.T)/w
            center = 1/(1+L.sum(1)) if j else np.full(6,.7)
            if j in (1,3,5,8):
                # Test shared gain across territories with bounded influence.
                raw = np.einsum('nrt,rt->nr',X[:m],beta)@mat
                err = prior[:,:m]*raw-y
                costs = ((err**2)/(1+(err/.34)**2)).sum((1,2))
                p = np.exp((costs.min()-costs)/.009)
                attenuation = np.tensordot(p/p.sum(),prior,axes=1)
            beta,_ = fit(w,z,attenuation[:m],center)
            drives = attenuation*np.einsum('nrt,rt->nr',X,beta)
            # Compare directed edges at matched robust loss. Pool ratios
            # toward a modest drainage fraction when data are sparse.
            for i in idx:
                u = drives[:m,i]
                dest = np.array([(i-1)%6,(i+1)%6])
                L[i] = 0
                err = (y-drives[:m]@(np.eye(6)+L))[:,dest]
                grid = np.linspace(.25,.71,24)
                def loss(x):
                    return x*x/(1+(x/cutoff)**2)
                delta = loss(err[:,:,None]-u[:,None,None]*grid)-loss(err[:,:,None])
                costs = delta.sum(0)+.084*(grid-.445)**2
                prob = np.exp((costs.min()-costs)/.006)
                L[i,dest] = prob@grid/prob.sum()
        return (drives[m:]@(np.eye(6)+L)).clip(-4,4)
