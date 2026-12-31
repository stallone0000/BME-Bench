#!/bin/bash
set -euo pipefail
cd /workspace
sed -i '/        """Return (denoised fractions/,$d' panel/vae.py
cat >> panel/vae.py <<'PY'
        """Joint correction of capture, cell state and reconstruction memory."""
        import numpy as np
        from scipy.special import softmax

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

        initial_gain = gain
        def power32(x):
            x = x*x
            x = x*x
            x = x*x
            x = x*x
            return x*x

        def recover(prior_width):
            gain = initial_gain.copy()
            mult = 2. if prior_width else 1.
            # Robust control-adjusted log ratios for the four processing strata.
            cond = (block//2)%2
            residual = np.log((x+1.0)/(depth*spikes+1.0)) - .77*track[:,None]*axis - gain[block]
            residual -= residual.mean(1,keepdims=True)
            residual = residual.clip(-2.6,2.6)
            rng = np.random.default_rng(17)
            # Learn a common initialization on the entire cohort so that a
            # rare state in one condition has support from the other.
            r = residual - residual.mean(0)
            pc = r@np.linalg.eigh(r.T@r)[1][:,-2:]
            best = np.inf
            for _ in range(5):
                centers = pc[rng.choice(n,4,replace=False)]
                for _ in range(10):
                    dist = ((pc[:,None]-centers)**2).sum(2)
                    z = dist.argmin(1)
                    hot = np.eye(4)[z]
                    centers = (hot.T@pc)/hot.sum(0).clip(1)[:,None]
                obj = dist.min(1).sum()
                if obj < best:
                    best = obj
                    group = z + 4*cond
            hot = np.eye(8)[group]
            raw = ((hot.T@r)/(hot.sum(0)[:,None]+1)).reshape(2,4,ng)
            effects = (1.2*(raw-raw.mean(1,keepdims=True))).reshape(8,ng)
            local = np.zeros((2*B,ng))
            unit = (block//2)*4
            offset = effects[group]

            def update_local(score,info):
                # Local responses for the two technical factors add in log space.
                # Pool across replicate blocks. Opposite corners of the mixture
                # have opposite shifts, with signs determined by spectral centers.
                idx = unit+group%4
                grad = aggregate(score,idx,2*B).reshape(-1,4,ng)
                mass = aggregate(info,idx,2*B).reshape(-1,4,ng)
                for c in range(2):
                    e = effects[4*c:4*c+4]
                    opp = max([[1,0,3,2],[2,3,0,1],[3,2,1,0]],
                              key=lambda j: ((e-e[j])**2).sum())
                    pairs = np.arange(c,B//2,2)
                    g = grad[pairs]
                    w = mass[pairs]
                    u = local.reshape(-1,4,ng)[pairs]
                    reg = 4.
                    step = (g-g[:,opp]-reg*u)/(w+w[:,opp]+reg)
                    u += .62*step.clip(-1,1)
                    u -= u.mean(2,keepdims=True)
                    local.reshape(-1,4,ng)[pairs] = u

            def starts():
                affinity = []
                for a in ref:
                    mu = softmax(np.log((1-f)*a + f*soup) + gain[block] + offset +
                                 .75*track[:,None]*axis,axis=1)
                    affinity.append((root*np.sqrt(mu)).sum(1))
                return np.argsort(-np.stack(affinity,1),axis=1)

            def fit(labels, param, prior, iterations, update):
                nonlocal gain, frac, offset
                basis = v[labels]
                intercept = np.log(ref[labels])
                prec = np.array([2.,2.,2.,12.])
                for it in range(iterations):
                    p = softmax(intercept + np.einsum('ni,nig->ng',param[:,:3],basis),1)
                    mix = (1-f)*p+f*soup
                    eta = gain[block]+offset+param[:,3:4]*axis
                    prob = softmax(np.log(mix)+eta,1)
                    mu = depth*prob
                    # A zero can also be a failed capture. Profile out library size
                    # using the expected mass of probes with active detection.
                    phi = 32.
                    for _ in range(2):
                        erased = np.where(x==0, 1/(1+(1-frac)/frac *
                                               1/power32(1+mu/phi)),0)
                        if update:
                            frac = np.clip(erased.mean(),.02,.25)
                        mu = prob*depth/(1-(erased*prob).sum(1,keepdims=True))
                    wt = 1/(1+mu/phi)
                    info = mu*wt*(1-erased)
                    score = x*wt-info
                    # profile out a per-cell offset
                    mass = info.sum(1,keepdims=True)
                    score -= info*(score.sum(1,keepdims=True)/mass)
                    if it==iterations-1:
                        cost = (np.log1p(mu/phi)*(phi+x)-x*np.log(mu)).sum(1)
                        cost -= np.where(x==0, np.log1p(frac/(1-frac)*power32(1+mu/phi)),0).sum(1)
                        cost += .5*((param-prior)**2*prec).sum(1)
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
                        shift = (aggregate(score)+mult*(ctrl-cm)-2*gain)/(aggregate(info)+mult*cm+2)
                        # Share residual capture evidence between the block
                        # standards and all cells in the same processing stratum.
                        adj = (aggregate(score,group,8)-effects*3)/(aggregate(info,group,8)+3)
                        effects[:] += .49*adj.clip(-.85,.85)
                        effects[:] -= effects.mean(1,keepdims=True)
                        layers = effects.reshape(2,4,ng)
                        layers -= layers.mean(1,keepdims=True)
                        update_local(score,info)
                        offset = effects[group]+local[unit+group%4]
                        gain += .47*shift.clip(-1.2,1.2)
                        gain -= gain.mean(1,keepdims=True)

            def reassign(p,a):
                # Compare technical hypotheses at a common biological fit.
                nonlocal offset,group
                logits = np.log((1-f)*p+f*soup)+gain[block]+a[:,3:4]*axis
                costs = []
                for k in range(4):
                    prob = softmax(logits + effects[4*cond+k]+local[unit+k],1)
                    mu = depth*prob
                    for _ in range(2):
                        zi = (x==0)/(1+(1-frac)/frac/power32(1+mu/32))
                        mu = depth*prob/(1-(zi*prob).sum(1,keepdims=True))
                    ll = x*np.log(mu)-(32+x)*np.log1p(mu/32)
                    ll += (x==0)*np.log1p(frac/(1-frac)*power32(1+mu/32))
                    costs.append(-ll.sum(1))
                group = 4*cond + np.argmin(costs,axis=0)
                offset = effects[group]+local[unit+group%4]

            frac = .09
            rank = starts()
            prior = np.zeros((n,4))
            prior[:,3] = .56*track+.44*(aggregate(track[:,None])[:,0]/(n/B))[block]
            dominant = np.bincount(rank[:,0],minlength=6).argmax()
            initial = np.where((rank[:,:prior_width+1]==dominant).any(1),dominant,rank[:,0])
            a,p,_ = fit(initial,prior.copy(),prior,6,True)
            reassign(p,a)
            rank = starts()
            initial = np.where((rank[:,:prior_width+1]==dominant).any(1),dominant,rank[:,0])
            a,p,_ = fit(initial,prior.copy(),prior,6,True)
            reassign(p,a)
            groups = block//2
            freq = aggregate(np.ones((n,1)),groups,B//2)
            prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
            # Borrow lineage abundance information across paired sublibraries.
            abundance = aggregate(np.eye(6)[rank[:,0]], groups, B//2)
            log_prior = np.log(1+abundance)[groups]
            rows = np.arange(n)
            costs = []
            candidates = starts()
            best = np.full(n,np.inf)
            label = candidates[:,0].copy()
            for j in range(3):
                t,pred,err = fit(candidates[:,j],prior.copy(),prior,5,False)
                err -= 1.3*log_prior[rows,candidates[:,j]] + (2 if prior_width else 0)*(candidates[:,j]==dominant)
                costs.append(err)
                take = err < best
                best[take],label[take],a[take] = err[take],candidates[take,j],t[take]
            prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
            for _ in range(2):
                mult = 1.
                a,p,_ = fit(label,a,prior,6,True)
                reassign(p,a)
                prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
                prior[:,3] = .80*track+.20*(aggregate(a[:,3:4])[:,0]/(n/B))[block]
            # Reevaluate the strongest competing lineages after calibration.
            previous = costs
            hypotheses, costs = [], []
            for j in np.argsort(np.stack(previous,1),axis=1)[:,:2].T:
                ids = candidates[rows,j]
                _,pred,err = fit(ids,prior.copy(),prior,5,False)
                hypotheses.append(pred)
                costs.append(err-1.2*log_prior[rows,ids])
            # Account for uncertain lineage calls near the decision surface.
            weights = softmax(-np.stack(costs,1)/1.45,axis=1)
            proposals = np.stack(hypotheses,1)
            p = np.einsum('ni,nij->nj',weights,proposals)
            # Compare count fit with a common dropout and dispersion scale.
            prob = softmax(np.log((1-f)*p+f*soup)+gain[block]+offset+a[:,3:4]*axis,1)
            mu = depth*prob
            for _ in range(2):
                zi = (x==0)/(1+11/power32(1+mu/32))
                mu = depth*prob/(1-(zi*prob).sum(1,keepdims=True))
            ll = x*np.log(mu)-(32+x)*np.log1p(mu/32)
            ll += (x==0)*np.log1p(power32(1+mu/32)/11)
            saturated = x*np.log(x.clip(1))-(32+x)*np.log1p(x/32)
            value = float((saturated-ll).mean())
            return value,p,np.bincount(label,minlength=6).max()/n


        # In skewed samples the block fit may absorb a major population
        # shift. If the count deviance remains high, try a second mode
        # with a dominant-lineage prior during initialization only.
        value,p,major = recover(0)
        if value > .60 and major > .38:
            alternate,q,_ = recover(4)
            if alternate < value:
                p = q

        # Improve count fidelity while keeping the cell readout exactly fixed.
        from panel import encode_panel, readout
        target = torch.tensor(p, dtype=torch.float32)
        from copy import copy
        z0 = encode_panel(copy(self), target)
        h = torch.zeros_like(z0)
        # Profile the decoder on the zero-token-mean subspace. Retain
        # the best feasible iterate separately for each cell.
        avg, sq = 0., 0.
        best_loss = torch.full((n,),torch.inf)
        best_h = torch.zeros_like(h)
        with torch.enable_grad():
            for i,rate in enumerate([.039,.032,.022,.012,0.]):
                h.requires_grad_()
                q = readout(self, z0+h)[1]
                loss = (q.sqrt()-target.sqrt()).square().sum(1)
                loss += .14*(torch.log1p(1e4*q)-torch.log1p(1e4*target)).square().mean(1)
                take = loss.detach() < best_loss
                best_h[take] = h.detach()[take]
                best_loss[take] = loss.detach()[take]
                if not rate:
                    break
                g = torch.autograd.grad(loss.sum(),h)[0]
                g -= g.mean(1,keepdim=True)
                avg = .75*avg+.25*g
                sq = .90*sq+.10*g.square()
                step = rate*np.sqrt(1-.90**(i+1))/(1-.75**(i+1))
                h = h.detach() - step*avg/(sq.sqrt()+1e-8)
                h -= h.mean(1,keepdim=True)
                h /= (h.square().mean((1,2),keepdim=True).sqrt()/.249).clamp_min(1)
        return p,best_h.numpy()
PY
