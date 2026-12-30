        import numpy as np
        from scipy.special import softmax, expit

        x = counts.astype(float)
        n, ng = x.shape
        B = len(standard)
        ref = reference.astype(float)
        v = programs.astype(float)
        blank = (empty+.5)/(empty.sum(1, keepdims=True)+.5*ng)
        soup = blank[block]
        f = np.clip(tracer[:, None], .02, .6)
        spikes = ref.mean(0)
        ctrl = standard.astype(float)
        gain = np.log((ctrl+2)/(ctrl.sum(1,keepdims=True)*spikes+2))
        gain -= gain.mean(1,keepdims=True)
        depth = x.sum(1,keepdims=True)
        root = np.sqrt(x/depth)

        def aggregate(a, labels=block, size=B):
            y = np.zeros((size,a.shape[1]))
            np.add.at(y,labels,a)
            return y

        def starts():
            affinity = []
            for a in ref:
                mu = softmax(np.log((1-f)*a + f*soup) + gain[block] +
                             .75*track[:,None]*axis,axis=1)
                affinity.append((root*np.sqrt(mu)).sum(1))
            return np.argsort(-np.stack(affinity,1),axis=1)

        def fit(labels, param, prior, iterations, update):
            nonlocal gain
            basis = v[labels]
            intercept = np.log(ref[labels])
            prec = np.array([1.8,1.8,1.8,11.])
            for it in range(iterations):
                p = softmax(intercept + np.einsum('ni,nig->ng',param[:,:3],basis),1)
                mix = (1-f)*p+f*soup
                eta = gain[block]+param[:,3:4]*axis
                prob = softmax(np.log(mix)+eta,1)
                mu = depth*prob
                # count score
                residual = (x-mu)/np.sqrt(mu+mu**2/30+.1)
                wt = np.minimum(1,2.5/(abs(residual)+1.e-8))/(1+mu/30)
                info = mu*wt
                score = (x-mu)*wt
                # profile out a per-cell offset
                mass = info.sum(1,keepdims=True)
                score -= info*(score.sum(1,keepdims=True)/mass)
                if it==iterations-1:
                    cost = ((np.sqrt(prob)-root)**2).sum(1)
                    return param,p,cost
                jac = np.empty((n,4,ng))
                jac[:,:3] = (basis-(basis*p[:,None,:]).sum(2,keepdims=True))*(
                    (1-f)*p/mix)[:,None,:]
                jac[:,3] = axis
                jac -= ((jac*info[:,None,:]).sum(2)/mass)[:,:,None]
                hess = (jac*info[:,None,:])@jac.transpose(0,2,1)+np.diag(prec)
                grad = np.einsum('nij,nj->ni',jac,score)-prec*(param-prior)
                step = np.linalg.solve(hess,grad[:,:,None])[:,:,0]
                param += .88*np.clip(step,-1.,1.)
                param[:,:3] = param[:,:3].clip(-2.6,2.6)
                if update:
                    cm = ctrl.sum(1,keepdims=True)*softmax(np.log(spikes)+gain,1)
                    shift = (aggregate(score)+ctrl-cm-3*gain)/(aggregate(info)+cm+3)
                    gain += .72*shift.clip(-1.2,1.2)
                    gain -= gain.mean(1,keepdims=True)

        rank = starts()
        prior = np.zeros((n,4))
        prior[:,3] = .72*track
        a,_,_ = fit(rank[:,0],prior.copy(),prior,7,True)
        candidates = starts()
        best = np.full(n,np.inf)
        label = candidates[:,0].copy()
        for j in range(3):
            t,_,err = fit(candidates[:,j],prior.copy(),prior,7,False)
            take = err < best
            best[take],label[take],a[take] = err[take],candidates[take,j],t[take]
        groups = block//2
        freq = aggregate(np.ones((n,1)),groups,B//2)
        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
        a,p,_ = fit(label,a,prior,8,True)
        return p, np.zeros((n,4,24),np.float32)
