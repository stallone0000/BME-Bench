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

        def starts():
            affinity = []
            for a in ref:
                mu = softmax(np.log((1-f)*a + f*soup) + gain[block] +
                             .75*track[:,None]*axis,axis=1)
                affinity.append((root*np.sqrt(mu)).sum(1))
            return np.argsort(-np.stack(affinity,1),axis=1)

        def fit(labels, param, prior, iterations, update):
            nonlocal gain, frac
            basis = v[labels]
            intercept = np.log(ref[labels])
            prec = np.array([2.,2.,2.,12.])
            for it in range(iterations):
                p = softmax(intercept + np.einsum('ni,nig->ng',param[:,:3],basis),1)
                mix = (1-f)*p+f*soup
                eta = gain[block]+param[:,3:4]*axis
                prob = softmax(np.log(mix)+eta,1)
                mu = depth*prob
                # A zero can also be a failed capture. Profile out library size
                # using the expected mass of probes with active detection.
                phi = 32.
                for _ in range(2):
                    erased = np.where(x==0, 1/(1+(1-frac)/frac *
                                           (1+mu/phi)**(-phi)),0)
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
                    cost -= np.where(x==0, np.log1p(frac/(1-frac)*(1+mu/phi)**phi),0).sum(1)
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
                    shift = (aggregate(score)+ctrl-cm-2*gain)/(aggregate(info)+cm+2)
                    gain += .72*shift.clip(-1.2,1.2)
                    gain -= gain.mean(1,keepdims=True)

        frac = .09
        rank = starts()
        prior = np.zeros((n,4))
        prior[:,3] = .56*track+.44*(aggregate(track[:,None])[:,0]/(n/B))[block]
        a,_,_ = fit(rank[:,0],prior.copy(),prior,10,True)
        groups = block//2
        freq = aggregate(np.ones((n,1)),groups,B//2)
        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
        # Borrow lineage abundance information across paired sublibraries.
        abundance = aggregate(np.eye(6)[rank[:,0]], groups, B//2)
        log_prior = np.log(1+abundance)[groups]
        rows = np.arange(n)
        hypotheses = []
        costs = []
        candidates = starts()
        best = np.full(n,np.inf)
        label = candidates[:,0].copy()
        for j in range(4):
            t,pred,err = fit(candidates[:,j],prior.copy(),prior,7,False)
            err -= 1.3*log_prior[rows,candidates[:,j]]
            hypotheses.append(pred)
            costs.append(err)
            take = err < best
            best[take],label[take],a[take] = err[take],candidates[take,j],t[take]
        prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
        for _ in range(2):
            a,p,_ = fit(label,a,prior,8,True)
            prior[:,:3] = (aggregate(a[:,:3],groups,B//2)/(freq+4))[groups]
            prior[:,3] = .80*track+.20*(aggregate(a[:,3:4])[:,0]/(n/B))[block]
        # Account for uncertain lineage calls near the decision surface.
        weights = softmax(-np.stack(costs,1)/1.45,axis=1)
        proposals = np.stack(hypotheses,1)
        proposals[rows,weights.argmax(1)] = p
        p = np.einsum('ni,nij->nj',weights,proposals)
        # Improve count fidelity while keeping the cell readout exactly fixed.
        from panel import encode_panel, readout
        target = torch.tensor(p, dtype=torch.float32)
        z0 = encode_panel(self, target)
        h = torch.zeros_like(z0)
        avg, sq = 0., 0.
        with torch.enable_grad():
            for _ in range(2):
                h.requires_grad_()
                q = readout(self, z0+h)[1]
                obj = ((q.sqrt()-target.sqrt()).square()).sum()
                g = torch.autograd.grad(obj,h)[0]
                g -= g.mean(1, keepdim=True)
                avg = .65*avg+.35*g
                sq = .85*sq+.15*g.square()
                h = h.detach()*.94 - .029*avg/(sq.sqrt()+.00008)
                h -= h.mean(1, keepdim=True)
                h /= (h.square().mean((1,2),keepdim=True).sqrt()/.245).clamp_min(1)
        return p,h.numpy()
PY
