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
        def bouts(e):
            # Augment the hidden state by elapsed bout age. A censored
            # terminal bout needs no observed transition at the run end.
            k,n,_ = e.shape
            a = max(2,n//8)
            b = max(a,n//4)
            hazard = np.zeros(b)
            hazard[a-1:] = 1./np.arange(b-a+1,0,-1)
            likelihood = np.exp(e[:,:,:,None])
            fwd = np.zeros((k,n,2,b))
            fwd[:,0,:,0] = .5
            logz = np.zeros(k)
            for t in range(n):
                if t:
                    prev = fwd[:,t-1]
                    fwd[:,t,:,0] = prev[:,::-1]@hazard
                    fwd[:,t,:,1:] = prev[:,:,:-1]*(1-hazard[:-1])
                fwd[:,t] *= likelihood[:,t]
                z = fwd[:,t].sum((1,2))
                logz += np.log(z)
                fwd[:,t] /= z[:,None,None]
            rev = np.ones_like(fwd[:,0])
            for t in reversed(range(n)):
                fwd[:,t] *= rev
                fwd[:,t] /= fwd[:,t].sum((1,2),keepdims=True)
                nxt = rev*likelihood[:,t]
                rev = nxt[:,::-1,:1]*hazard
                rev[:,:,:-1] += nxt[:,:,1:]*(1-hazard[:-1])
                rev /= rev.sum((1,2),keepdims=True)
            return logz, 2*fwd[:,:,1].sum(2)-1
        blocks = [bouts(e) for e in np.array_split(emission,3,axis=1)]
        orientation = sum(z for z,_ in blocks).argmax()
        state = np.concatenate([v[orientation] for _,v in blocks])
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
