#!/bin/bash
set -euo pipefail
cd /workspace
sed -i '/        """Return (denoised fractions/,$d' panel/vae.py
cat >> panel/vae.py <<'PY'
        """Joint negative-binomial fit to overlapping lysate pools."""
        import numpy as np
        from scipy.special import expit, softmax

        n, g = counts.shape
        if n < 3 or n % 3:
            prob = counts + 0.5
            return prob/prob.sum(1,keepdims=True), np.zeros((n,4,24))

        # Physical incidence in each triplet.
        rows = np.arange(n)
        nxt = np.roll(rows.reshape(-1,3),-1,axis=1).ravel()
        prev = nxt[nxt]
        x = counts.astype('f')
        ax, meter = axis.astype('f'), track[:,None].astype('f')
        unit = block//2
        b = len(standard)
        m = b//2
        def center(a):
            return a-a.mean(-1,keepdims=True)
        def norm(a):
            return a/a.sum(-1,keepdims=True)
        def aggregate(v, ids, size):
            out = np.zeros((size,v.shape[1]),'f')
            np.add.at(out, ids, v)
            return out
        ambient = norm(empty.astype('f')+0.5)[block]
        frac = tracer[:,None].astype('f').clip(.02,.60)
        blank = frac*ambient
        beta = center(np.log((standard.astype('f')+.7)/reference.mean(0)))
        first_row = np.unique(block,return_index=True)[1]
        bias = beta[block]
        base = np.log(reference)
        depth = x.sum(1,keepdims=True)

        # Identify the two signed lot effects before fitting their local shifts.
        raw = center(np.log(x+.8)-bias-meter*ax-np.log(blank+(1-frac)*reference.mean(0)))
        atlas = np.vstack((center(base),programs.reshape(-1,g),ax))
        basis = np.linalg.svd(atlas,full_matrices=False)[2]
        r = raw - (raw@basis.T)@basis
        r -= r.mean(0)
        pc = r@np.linalg.eigh(r.T@r)[1][:,-3:]
        rng = np.random.default_rng(351)
        best = np.inf
        for _ in range(10):
            centers = pc[rng.choice(n,4,replace=False)]
            for __ in range(12):
                dist = ((pc[:,None]-centers)**2).sum(-1)
                hot = np.eye(4,dtype='f')[dist.argmin(1)]
                total = hot.sum(0)[:,None].clip(1)
                centers = hot.T@pc/total
            if dist.min(1).sum()<best:
                best = dist.min(1).sum()
                cluster = dist.argmin(1)
                means = hot.T@raw/total

        signs = np.array([[-1,-1,1],[-1,1,-1],[1,-1,-1],[1,1,1]],'f')
        order = min(([0,1,2,3],[0,2,3,1],[0,1,3,2]),
                    key=lambda o: np.linalg.norm(signs[:,2]@means[o]))
        state = np.argsort(order)[cluster]
        init = signs.T@means[order]*.26
        profiles = np.tile(init[:2],(m,1,1))
        cross = init[2].copy()
        # Hierarchical prior for two signed responses and one common interaction.
        cond = np.arange(m)%2
        cov = .76**2 + .22**2*(cond[:,None]==cond) + .43**2*np.eye(m)
        reg = np.zeros((b+1,b+1),'f')
        reg[:b,:b] = np.kron(np.linalg.inv(cov),np.eye(2))
        reg[b,b] = 24.
        amp = np.zeros((n,2),'f')
        exposure = meter.copy()
        def effects():
            return profiles[unit]*signs[state,:2,None]
        def offset():
            return (bias + exposure*ax + (effects()*(1+amp[:,:,None])).sum(1)
                    + signs[state,2,None]*cross)
        def calibrate(score, info, rate):
            design = np.zeros((n,b+1),'f')
            design[rows,2*unit] = signs[state,0]*(1+amp[:,0])
            design[rows,2*unit+1] = signs[state,1]*(1+amp[:,1])
            design[:,b] = signs[state,2]
            old = np.vstack((profiles.reshape(b,g),cross))
            grad = design.T@score-reg@old
            hess = np.broadcast_to(reg,(g,b+1,b+1)).copy()
            for j in range(m):
                mask = unit==j
                ids = np.array([2*j,2*j+1,b])
                d = design[mask][:,ids]
                curvature = (d[:,:,None]*d[:,None,:]).reshape(-1,9).T@info[mask]
                hess[:,ids[:,None],ids] += curvature.T.reshape(g,3,3)
            upd = np.linalg.solve(hess,grad.T[:,:,None])[:,:,0].T
            new = center(old+rate*center(upd).clip(-.65,.65))
            profiles[:] = new[:b].reshape(m,2,g)
            cross[:] = new[b]
            err = aggregate(score,block,b)
            wt = aggregate(info,block,b)
            inc = (err-78*(bias[first_row]-beta))/(wt+78)
            bias[:] += .38*center(inc.clip(-.5,.5))[block]

        theta = 48.
        zi = .045
        def likelihood(prob, obs, size):
            mu = size*prob
            for _ in range(2):
                q = 1+mu/theta
                t = 1/q
                t = t*t
                t = t*t
                t = t*t
                t = t*t
                drop = (obs==0)/(1+((1-zi)/zi)*t*t*t)
                mu = size*prob/(1-(prob*drop).sum(-1,keepdims=True)).clip(.1)
            info = mu*(1-drop)/(1+mu/theta)
            score = obs/(1+mu/theta)-info
            # Limit leverage of high-count probes during initial calibration.
            bound = 4.5*np.sqrt(info+1)
            score = np.clip(score,-bound,bound)
            score -= info*(score.sum(-1,keepdims=True)/info.sum(-1,keepdims=True).clip(.1))
            return score,info,drop
        def dev(prob,obs,size):
            mu = prob*size
            logq = theta*np.log1p(mu/theta)
            cost = (1+obs/theta)*logq-obs*np.log(mu.clip(1e-10))
            return np.where(obs==0,-np.log(zi+(1-zi)*np.exp(-logq)),cost).sum(-1)
        def regroup(mix):
            nonlocal state
            pred = np.log(mix)+bias+exposure*ax
            losses = []
            for s in signs:
                p = softmax(pred+(s[:2]@(profiles[unit]))+s[2]*cross,axis=1)
                losses.append(dev(p,x,depth*1.06))
            state = np.argmin(losses,axis=0)

        mix = blank+(1-frac)*reference.mean(0)
        for it in range(9):
            if it in (2,5):
                regroup(mix)
            score,info,_ = likelihood(softmax(np.log(mix)+offset(),axis=1),x,depth)
            calibrate(score,info,.64)
            move = ((score@ax)[:,None]-10*(exposure-meter))/((info@(ax*ax))[:,None]+10)
            exposure += .65*move.clip(-.4,.4)

        # Screen complete triples by the three incident pair likelihoods.
        # Compare both possible cartridge orientations across each set
        # of paired lanes. Each permutation has identical single-well support.
        def identify():
            pairs = (.73*reference[:,None]+.27*reference[None,:]).reshape(36,g)
            raw = blank[:,None,:]+(1-frac[:,None,:])*pairs
            prob = norm(raw*np.exp(offset()[:,None,:].clip(-25,25)))
            costs = dev(prob,x[:,None,:],depth[:,None,:]*1.05).reshape(-1,3,6,6)
            def joint(c):
                table = c[:,0,:,:,None]+c[:,1,None,:,:]+c[:,2].transpose(0,2,1)[:,:,None,:]
                return table.reshape(-1,216)
            left = joint(costs)
            right = joint(costs.transpose(0,1,3,2))
            margin = (right.min(1)-left.min(1)).clip(-50,50)
            lane = 1-2*(block%2)
            cond_id = unit%2
            evidence = np.bincount(cond_id[::3],weights=margin*lane[::3],minlength=2)
            polarity = lane*np.where(evidence[cond_id]>0,1,-1)
            chosen = np.where(polarity[::3]>0,left.argmin(1),right.argmin(1))
            return (np.stack(np.unravel_index(chosen,(6,6,6)),1).ravel(),
                    polarity[first_row,None].astype('f'))

        labels, nominal = identify()
        a = np.zeros((n,3),'f')
        prior = np.zeros((m*6,3),'f')
        mass = np.zeros((n,1),'f')
        valve = nominal.copy()
        def ratio():
            return expit(mass-mass[nxt]+valve[block])
        def clean():
            return softmax(base[labels]+np.einsum('ni,nig->ng',a,programs[labels]),axis=1)
        def mixture(p,l):
            return blank+(1-frac)*(l*p+(1-l)*p[nxt])
        # Joint Fisher step per triplet. Each edge carries two sources
        # with shared activities and log yields, but local capture noise.
        def fit(adapt):
            nonlocal zi
            p,l = clean(),ratio()
            mix = mixture(p,l)
            score,info,missing = likelihood(softmax(np.log(mix)+offset(),axis=1),x,depth)
            zi = np.clip(.6*zi+.4*missing.mean(),.01,.15)
            basis = programs[labels]
            der = (basis-(basis*p[:,None]).sum(-1,keepdims=True))*p[:,None]
            scale = (1-frac)/mix
            diff = (p-p[nxt])*l*(1-l)*scale
            jac = np.empty((n,11,g),'f')
            jac[:,:3] = der*(l*scale)[:,None]
            jac[:,3] = diff
            jac[:,4:7] = der[nxt]*((1-l)*scale)[:,None]
            jac[:,7] = -diff
            jac[:,8] = ax
            jac[:,9:] = effects()
            jac -= ((jac*info[:,None]).sum(2)/info.sum(1,keepdims=True).clip(.1))[:,:,None]
            h = (jac*info[:,None])@jac.transpose(0,2,1)
            grad = np.einsum('nij,nj->ni',jac,score)
            # Triplet variable order: 3 source vectors of length 4,
            # then 3 sets of exposure and main-effect amplitudes.
            mat = np.zeros((n//3,21,21),'f')
            rhs = np.zeros((n//3,21),'f')
            for j in range(3):
                ids = np.r_[(4*j+np.arange(8))%12,12+3*j+np.arange(3)]
                mat[:,ids[:,None],ids] += h[j::3]
                rhs[:,ids] += grad[j::3]
            delta = np.hstack((np.hstack((a-prior[6*unit+labels],mass)).reshape(-1,12),
                               np.hstack((exposure-meter,amp)).reshape(-1,9)))
            penalty = np.array([2.1,2.1,2.1,5.5]*3+[10,112,112]*3,'f')
            mat[:,np.arange(21),np.arange(21)] += penalty+.5
            step = np.linalg.solve(mat,(rhs-penalty*delta)[:,:,None])[:,:,0]
            bio = step[:,:12].reshape(n,4)
            tech = step[:,12:].reshape(n,3)
            a[:] = (a+.88*bio[:,:3].clip(-1,1)).clip(-2.3,2.3)
            mass[:] += .83*bio[:,3:].clip(-.6,.6)
            exposure[:] += .85*tech[:,:1].clip(-.45,.45)
            exposure[:] = np.clip(exposure,meter-1.3,meter+1.3)
            amp[:] = (amp+.82*tech[:,1:]).clip(-.3,.3)
            if adapt:
                calibrate(score,info,.55)
                valve[:] += .66*(aggregate(grad[:,3:4],block,b)-16*(valve-nominal))/(aggregate(h[:,3,3:4],block,b)+16)
                group = 6*unit+labels
                prior[:] = aggregate(a,group,m*6)/(4+np.bincount(group,minlength=m*6)[:,None])
            return mix

        # Reconsider all six source identities against BOTH incident wells.
        def reconsider():
            nonlocal labels
            p,l = clean(),ratio()
            off = offset()
            seed = prior[6*unit[:,None]+np.arange(6)]
            t = seed.copy()
            fixed1 = blank+(1-frac)*(1-l)*p[nxt]
            fixed2 = blank[prev]+(1-frac[prev])*l[prev]*p[prev]
            for j in range(3):
                cand = softmax(base+np.einsum('nki,kig->nkg',t,programs),axis=2)
                grad = 2.1*(seed-t)
                hess = np.broadcast_to(2.1*np.eye(3,dtype='f'),(n,6,3,3)).copy()
                cost = 1.05*((seed-t)**2).sum(2)
                for ids,fixed,amount in ((rows,fixed1,(1-frac)*l),(prev,fixed2,(1-frac[prev])*(1-l[prev]))):
                    part = cand*amount[:,None]
                    mix = fixed[:,None]+part
                    prob = norm(mix*np.exp(off[ids,None].clip(-25,25)))
                    if j==2:
                        cost += dev(prob,x[ids,None],depth[ids,None]*(1+zi))
                        continue
                    sc,inf,_ = likelihood(prob,x[ids,None],depth[ids,None])
                    jac = programs[None]-(cand[:,:,None]*programs[None]).sum(-1,keepdims=True)
                    jac *= (part/mix)[:,:,None]
                    jac -= ((jac*inf[:,:,None]).sum(-1)/inf.sum(-1,keepdims=True).clip(.1))[:,:,:,None]
                    grad += np.einsum('nkig,nkg->nki',jac,sc)
                    hess += (jac*inf[:,:,None])@jac.transpose(0,1,3,2)
                if j<2:
                    t += np.linalg.solve(hess,grad[:,:,:,None])[:,:,:,0].clip(-1,1)
                    np.clip(t,-2.3,2.3,out=t)
            gain = cost[rows,labels]-cost.min(1)
            change = gain>1.
            labels[change] = cost.argmin(1)[change]
            a[change] = t[rows[change],labels[change]]

        for i in range(18):
            mix = fit(i<16)
            if i in (3,10):
                regroup(mix)
            if i in (5,13):
                reconsider()
        p = clean()
        # Improve count fidelity while keeping the cell readout exactly fixed.
        from panel import encode_panel
        target = torch.tensor(p, dtype=torch.float32)
        from copy import copy
        z0 = encode_panel(copy(self), target)
        gene_ids = torch.arange(g).expand(n,-1)
        embedding = self._build_gene_embeddings({},gene_ids)
        gate = torch.sigmoid(self.z_query_gate(self.get_decoder_query_representation(z0)))
        query = embedding*gate[:,None]
        h = torch.zeros_like(z0)
        # Profile the decoder on the zero-token-mean subspace. Retain
        # the best feasible iterate separately for each cell.
        avg, sq = 0., 0.
        best_loss = torch.full((n,),torch.inf)
        best_h = torch.zeros_like(h)
        with torch.enable_grad():
            for i,rate in enumerate([.046,.042,.035,.028,.019,.011,0.]):
                h.requires_grad_()
                # The zero-mean constraint makes the gene queries invariant.
                tokens = query
                for layer in self.decoder_blocks:
                    tokens = layer(tokens,z0+h)
                q = self.output_proj(tokens)[...,0].softmax(-1)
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
