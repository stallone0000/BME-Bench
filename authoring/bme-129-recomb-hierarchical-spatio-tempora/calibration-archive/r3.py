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

        def f(v):
            z = torch.from_numpy(v).reshape(p,l,n).requires_grad_()
            blocks, x = decode(z)
            clean = windows(blocks, mu, sd, w)
            codes = self(scanner(clean,record['mixing'],record['nuisance']))
            rss = sum(((y-t).square()*k).sum() for y,t,k in zip(codes,data,weights))
            loss = .5*(rss / record['sigma']**2 + ((prec @ x)*x).sum()+((x[::l]*scale-pilot).square().sum()/eps**2))
            loss.backward()
            return loss.item(),z.grad.numpy().ravel()

        conditional = K-gain@H@K
        e,U = torch.linalg.eigh(conditional)
        basis = U[:,p:] * e[p:].sqrt()
        def relaxed(v):
            z = torch.from_numpy(v).reshape(-1,n).requires_grad_()
            r = trend+(basis@z).reshape(p,l,n)*scale
            cov = r.mT@r/l
            b = cov/sd[:,:,None]/sd[:,None,:]
            clean = windows(b, mu, sd, w)
            codes = self(scanner(clean,record['mixing'],record['nuisance']))
            rss = sum(((y-t).square()*k).sum() for y,t,k in zip(codes,data,weights))
            rms = cov.diagonal(dim1=-1,dim2=-2).sqrt()
            loss = .5*(rss/record['sigma']**2 + z.square().sum()
                       + (((rms-sd)/scale)**2).sum()*1000)
            loss.backward()
            return loss.item(),z.grad.numpy().ravel()

        fit = minimize(relaxed,np.zeros(basis.shape[1]*n),jac=True,method='L-BFGS-B',
                       options=dict(maxiter=230,maxcor=24))
        initial = trend+(basis@torch.from_numpy(fit.x).reshape(-1,n)).reshape(p,l,n)*scale
        for ridge in (.003,0.):
            prec = torch.linalg.inv(K+ridge*torch.eye(len(K),dtype=K.dtype))
            initial = torch.nn.functional.normalize(initial,dim=1)*((sd/scale)[:,None]**.55)
            fit = minimize(f, initial.numpy().ravel(), jac=True, method='L-BFGS-B',
                           options=dict(maxiter=125, maxcor=20))
            raw = torch.from_numpy(fit.x).reshape(p,l,n)
            initial = raw-raw.mean(1,keepdim=True)
        return decode(initial)[0]
