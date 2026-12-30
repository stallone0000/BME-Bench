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
        gain = torch.linalg.solve(A @ K @ A.T, A @ K).T
        scale = ((sd.square()+mu.square()).mean(0)/K[0,0]).sqrt()
        trend = (gain @ mu).reshape(p,l,n) - mu[:,None]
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
            loss = .5*(rss / record['sigma']**2 + ((prec @ x)*x).sum())
            loss.backward()
            return loss.item(),z.grad.numpy().ravel()

        initial = torch.nn.functional.normalize(trend,dim=1)*((sd/scale)[:,None]**.65)
        fit = minimize(f, initial.numpy().ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=180, maxcor=16))
        return decode(torch.from_numpy(fit.x).reshape(p,l,n))[0]
