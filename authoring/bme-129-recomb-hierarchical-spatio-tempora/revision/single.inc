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
        prec = torch.linalg.inv(K)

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

        # Check strongest competing joint sign and motion proposals against
        # the exact residual of the entire acquisition.
        def residual():
            return ((pack(self(field))-target).square()*mask).sum(1)
        for sweep in range(2):
            changed = False
            costs = residual()
            best = costs.sum()
            for j in costs.argsort(descending=True):
                innovation = target[j]-pack(self(field))[j]+field[j].flatten()@transfer
                loss = ((design[j]-innovation).square()*mask[j]).sum(1)
                shortlist = loss.view(-1,len(flips)).min(0)
                for pattern in shortlist.values.topk(3,largest=False).indices:
                    trial = shortlist.indices[pattern]*len(flips)+pattern
                    if trial == choice[j]:
                        continue
                    field[j] = bank[j,trial]
                    cost = residual().sum()
                    if cost < best:
                        choice[j] = trial
                        best = cost
                        changed = True
                field[j] = bank[j,choice[j]]
            if not changed:
                break
        orientation = flips[choice%len(flips)]
        start = levels[choice//len(flips)].logit()
        def discrepancy(clean, logit):
            power = logit.sigmoid()
            noise = record['nuisance']+power[:,None,None]*record['motion']
            codes = self(scanner(clean,record['mixing'],noise)*orientation)
            rss = sum(((y-t).square()*mask).sum() for y,t,mask in zip(codes,data,weights))
            return rss/record['sigma']**2 + logit.square().sum()
        def f(v):
            allvars = torch.from_numpy(v).requires_grad_()
            z = allvars[k:].reshape(p,l,n)
            blocks, x = decode(z)
            clean = windows(blocks, mu, sd, w)
            loss = .5*(discrepancy(clean,allvars[:k]) + ((prec @ x)*x).sum()+((x[::l]*scale-pilot).square().sum()/eps**2))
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
        for ridge in (.003,0.):
            prec = torch.linalg.inv(K+ridge*torch.eye(len(K),dtype=K.dtype))
            initial = torch.nn.functional.normalize(initial,dim=1)*((sd/scale)[:,None]**.55)
            fit = minimize(f, np.r_[fit.x[:k],initial.numpy().ravel()], jac=True, method='L-BFGS-B',
                           options=dict(maxiter=30, maxcor=20))
            raw = torch.from_numpy(fit.x[k:]).reshape(p,l,n)
            initial = raw-raw.mean(1,keepdim=True)
        return decode(initial)[0], torch.from_numpy(fit.x[:k]).sigmoid()
