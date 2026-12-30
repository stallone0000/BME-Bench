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
        base = scanner(windows(seed_blocks,mu,sd,w),record['mixing'],
                       record['nuisance']+.5*record['motion'])

        def mismatch(field):
            return sum(((y-t).square()*mask).flatten(1).sum(1)
                       for y,t,mask in zip(self(field),data,weights))

        errors = torch.stack([mismatch(base*g) for g in flips])
        orientation = flips[errors.argmin(0)]
        # Test updates on interleaved frames with surrounding context intact.
        moves = 1 - 2*torch.eye(8,dtype=K.dtype).repeat_interleave(2,1)
        moves = moves[:,:,None]*moves[:,None,:]
        for sweep in range(5):
            changed = False
            for offset in range(3):
                ix = slice(offset,None,3)
                field = base*orientation
                costs = [mismatch(field)[ix]]
                for g in moves:
                    field[ix] = base[ix]*orientation[ix]*g
                    costs.append(mismatch(field)[ix])
                choice = torch.stack(costs).argmin(0)
                changed |= bool(choice.any())
                orientation[ix] *= torch.cat((torch.ones_like(moves[:1]),moves))[choice]
            if not changed:
                break

        # Check competing joint flips with temporal neighbors fixed.
        candidates = flips[errors.topk(10,dim=0,largest=False).indices]
        field = base*orientation
        for j in mismatch(field).argsort(descending=True)[:6]:
            best = mismatch(field).sum()
            for g in candidates[:,j]:
                if torch.equal(g,orientation[j]):
                    continue
                field[j] = base[j]*g
                cost = mismatch(field).sum()
                if cost < best:
                    best = cost
                    orientation[j] = g
            field[j] = base[j]*orientation[j]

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

        fit = minimize(relaxed,np.zeros(k+basis.shape[1]*n),jac=True,method='L-BFGS-B',
                       options=dict(maxiter=68,maxcor=24))
        initial = trend+(basis@torch.from_numpy(fit.x[k:]).reshape(-1,n)).reshape(p,l,n)*scale
        for ridge in (.003,0.):
            prec = torch.linalg.inv(K+ridge*torch.eye(len(K),dtype=K.dtype))
            initial = torch.nn.functional.normalize(initial,dim=1)*((sd/scale)[:,None]**.55)
            fit = minimize(f, np.r_[fit.x[:k],initial.numpy().ravel()], jac=True, method='L-BFGS-B',
                           options=dict(maxiter=44, maxcor=20))
            raw = torch.from_numpy(fit.x[k:]).reshape(p,l,n)
            initial = raw-raw.mean(1,keepdim=True)
        return decode(initial)[0], torch.from_numpy(fit.x[:k]).sigmoid()
