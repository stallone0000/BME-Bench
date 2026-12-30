    def reconstruct(self, record):
        from acquisition import scanner
        from patch_embed import windows
        import numpy as np
        from scipy.optimize import minimize

        mu, sd = record['mean'], record['sd']
        p, n = mu.shape
        l, w = record['length'], record['width']
        K = record['kernel']
        A = torch.eye(p, dtype=K.dtype).repeat_interleave(l, 1)/l
        pilot, eps = record['pilot'],record['pilot_sd']
        H = torch.cat((A,torch.eye(p*l,dtype=K.dtype)[::l]))
        noise = torch.diag(K.new_tensor([0.]*p+[eps**2]*p))
        gain = torch.linalg.solve(H @ K @ H.T + noise,H @ K).T
        scale = ((sd.square()+mu.square()).mean(0)/K[0,0]).sqrt()
        trend = (gain @ torch.cat((mu,pilot))).reshape(p,l,n) - mu[:,None]

        # Estimate a shared within-system source fraction from whitened means.
        white = torch.linalg.solve_triangular(torch.linalg.cholesky(A@K@A.T), mu, upper=False)
        norm = torch.nn.functional.normalize(white,dim=0)
        group = torch.arange(n)//4
        same = (group[:,None]==group).double()
        rho = ((norm.T@norm)[same.bool() & ~torch.eye(n,dtype=torch.bool)]).mean().clamp(.2,.8)
        spatial = torch.linalg.inv(rho*same+(1-rho)*torch.eye(n,dtype=K.dtype))

        def decode(z):
            residual = z-z.mean(1,keepdim=True)
            u = torch.nn.functional.normalize(residual,dim=1)
            x = mu[:,None]+u*(l**.5*sd[:,None])
            return u.mT @ u, x.flatten(0,1)/scale

        obs = [record[name] for name in ('fine','coarse')]
        weights = [y.isfinite().double() for y in obs]
        data = [y.nan_to_num() for y in obs]

        k = p-w+1
        # Candidate relative orientations, fixing the irrelevant common sign.
        from itertools import product
        signs = K.new_tensor([[1,*v] for v in product((-1,1),repeat=7)]).repeat_interleave(2,1)
        flips = signs[:,:,None]*signs[:,None,:]
        seed_blocks = decode(trend)[0]
        seed_clean = windows(seed_blocks,mu,sd,w)
        levels = K.new_tensor([.015,.035,.065,.12,.22,.38,.6,.85])
        bank = torch.stack([scanner(seed_clean,record['mixing'],
                       record['nuisance']+level*record['motion']) for level in levels])
        bank = (bank[:,None]*flips[:,None]).flatten(0,1).transpose(0,1).contiguous()
        def pack(values):
            return torch.cat([v.flatten(1) for v in values],1)

        # Local response at zero with both scan directions and both resolutions.
        impulse = torch.eye(n*n,dtype=K.dtype).reshape(-1,1,n,n,1)*1.e-5
        fine = self.stage(self.point(impulse),4)
        coarse = self.stage(self.merge(fine.permute(0,4,1,2,3)),2)
        transfer = pack([fine[...,0],coarse[...,:2]])/1.e-5
        design = bank.flatten(2) @ transfer
        target, mask = pack(data),pack(weights)
        idx = torch.arange(k)
        field = torch.zeros_like(seed_clean)
        choice = torch.zeros(k,dtype=torch.long)
        for sweep in range(7):
            old = choice.clone()
            for phase in range(3):
                ix = idx[phase::3]
                innovation = target[ix] - pack(self(field))[ix] + field[ix].flatten(1)@transfer
                costs = ((design[ix]-innovation[:,None]).square()*mask[ix,None]).sum(-1)
                choice[ix] = costs.argmin(1)
                field[ix] = bank[ix,choice[ix]]
            if torch.equal(old,choice):
                break

        # Revisit neighboring windows together. Rank proposals locally but
        # accept only improvements to the exact whole-run observation loss.
        def residual():
            return ((pack(self(field))-target).square()*mask).sum(1)

        costs = residual()
        best = costs.sum()
        for j in (costs[:-1]+costs[1:]).argsort(descending=True)[:5]:
            ix = idx[j:j+2]
            innovation = target[ix]-pack(self(field))[ix]+field[ix].flatten(1)@transfer
            loss = ((design[ix]-innovation[:,None]).square()*mask[ix,None]).sum(-1)
            shortlist = loss.view(2,-1,len(flips)).min(1)
            patterns = shortlist.values.topk(3,largest=False).indices
            trials = patterns+len(flips)*shortlist.indices.gather(1,patterns)
            trials = torch.cat((choice[ix,None],trials),1)
            for trial in torch.cartesian_prod(*[row.unique() for row in trials]):
                if torch.equal(trial,choice[ix]):
                    continue
                field[ix] = bank[ix,trial]
                cost = residual().sum()
                if cost < best:
                    choice[ix] = trial
                    best = cost
            field[ix] = bank[ix,choice[ix]]
        orientation = flips[choice%len(flips)]
        start = levels[choice//len(flips)].logit()
        def discrepancy(clean, logit):
            power = logit.sigmoid()
            noise = record['nuisance']+power[:,None,None]*record['motion']
            codes = self(scanner(clean,record['mixing'],noise)*orientation)
            rss = sum(((y-t).square()*mask).sum() for y,t,mask in zip(codes,data,weights))
            return rss/record['sigma']**2 + logit.square().sum()

        def perturb(step):
            delta = (transform @ step.reshape(n,p*l,1)).squeeze(-1)
            return initial + delta.T.reshape(p,l,n)*scale

        def constrained(v):
            allvars = torch.from_numpy(v).requires_grad_()
            blocks, x = decode(perturb(allvars[k:]))
            clean = windows(blocks, mu, sd, w)
            prior = ((prec @ x @ spatial)*x).sum()
            pilot_loss = ((x[::l]*scale-pilot)/eps).square().sum()
            loss = .5*(discrepancy(clean,origin+factor*allvars[:k]) + prior + pilot_loss)
            loss.backward()
            return loss.item(),allvars.grad.numpy().ravel()

        conditional = K-gain@H@K
        e,U = torch.linalg.eigh(conditional)
        basis = U[:,p:] * e[p:].sqrt()
        def relaxed(v):
            allvars = torch.from_numpy(v).requires_grad_()
            z = allvars[k:].reshape(-1,n)
            r = trend+(basis@z).reshape(p,l,n)*scale
            cov = r.mT@r/l
            b = cov/sd[:,:,None]/sd[:,None,:]
            clean = windows(b, mu, sd, w)
            rms = cov.diagonal(dim1=-1,dim2=-2).sqrt()
            loss = .5*(discrepancy(clean,allvars[:k]) + z.square().sum()
                       + (((rms-sd)/scale)**2).sum()*1000)
            loss.backward()
            return loss.item(),allvars.grad.numpy().ravel()

        fit = minimize(relaxed,np.r_[start.numpy(),np.zeros(basis.shape[1]*n)],jac=True,method='L-BFGS-B',
                       options=dict(maxiter=45,maxcor=24))
        initial = trend+(basis@torch.from_numpy(fit.x[k:]).reshape(-1,n)).reshape(p,l,n)*scale
        # Project conditional uncertainty onto the tangent planes of
        # the packet variance constraints before refining on the spheres.
        prec = torch.linalg.inv(K)
        origin = torch.from_numpy(fit.x[:k])
        for iterations in (55,70):
            initial = torch.nn.functional.normalize(initial-initial.mean(1,keepdim=True),dim=1)
            radial = initial.permute(2,0,1)[:,:,None,:]*torch.eye(p,dtype=K.dtype)[None,:,:,None]
            cross = radial.flatten(2) @ conditional
            gram = cross @ radial.flatten(2).mT
            cov = conditional - cross.mT @ torch.linalg.solve(gram+1.e-6*torch.eye(p,dtype=K.dtype),cross)
            transform = torch.linalg.cholesky(cov+1.e-5*torch.eye(p*l,dtype=K.dtype))
            initial = initial*(l**.5*sd[:,None])
            factor = .014/(origin.sigmoid()+.04)
            fit = minimize(constrained, np.zeros(k+p*l*n), jac=True, method='L-BFGS-B',
                           options=dict(maxiter=iterations,maxcor=30))
            initial = perturb(torch.from_numpy(fit.x[k:]))
            origin = origin + factor*torch.from_numpy(fit.x[:k])
        return decode(initial)[0], origin.sigmoid()
