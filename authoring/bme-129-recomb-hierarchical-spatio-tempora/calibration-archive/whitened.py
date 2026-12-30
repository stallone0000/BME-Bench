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
        trend = gain @ mu - A.T @ mu*l
        conditional = K - gain @ A @ K
        ev, U = torch.linalg.eigh(conditional)
        factor = U[:,p:] * ev[p:].clamp_min(1.e-9).sqrt()

        def decode(z):
            x = (trend + (factor @ z)*scale).reshape(p,l,n)
            rms = (x.square().mean(1)+1.e-14).sqrt()
            u = x / rms[:,None]
            return u.mT @ u / l, rms

        obs = [record[name] for name in ('fine','coarse')]
        weights = [y.isfinite().double() for y in obs]
        data = [y.nan_to_num() for y in obs]

        def f(v):
            z = torch.from_numpy(v).reshape(-1,n).requires_grad_()
            blocks, rms = decode(z)
            clean = windows(blocks, mu, sd, w)
            codes = self(scanner(clean,record['mixing'],record['nuisance']))
            rss = sum(((y-t).square()*k).sum() for y,t,k in zip(codes,data,weights))
            loss = .5*(rss / record['sigma']**2 + z.square().sum()
                       + (((rms-sd)/scale)**2).sum()*300)
            loss.backward()
            return loss.item(),z.grad.numpy().ravel()

        fit = minimize(f, np.zeros(factor.shape[1]*n), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=130, maxcor=16))
        return decode(torch.from_numpy(fit.x).reshape(-1,n))[0]
