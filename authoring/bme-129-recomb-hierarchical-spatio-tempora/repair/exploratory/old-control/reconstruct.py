    def reconstruct(self, record):
        import numpy as np
        from scipy.optimize import minimize
        from acquisition import scanner
        from patch_embed import windows

        # Interpolate packet means with the calibrated temporal covariance.
        m, s, K = record['mean'], record['sd'], record['kernel']
        p,n = m.shape
        l,w = record['length'],record['width']
        A = torch.eye(p,dtype=m.dtype).repeat_interleave(l,1)/l
        pilot, eps = record['pilot'],record['pilot_sd']
        H = torch.cat((A,torch.eye(p*l,dtype=K.dtype)[::l]))
        noise = torch.diag(K.new_tensor([0.]*p+[eps**2]*p))
        x0 = K @ H.T @ torch.linalg.solve(H @ K @ H.T+noise,torch.cat((m,pilot)))
        x0 = x0.reshape(p,l,n)-m[:,None]
        init = torch.nn.functional.normalize(x0,dim=1)*l**.5
        obs = [record['fine'], record['coarse']]
        masks = [y.isfinite() for y in obs]
        ys = [y[mask] for y,mask in zip(obs,masks)]
        amp = (s.square()+m.square()).mean(0).sqrt()

        # Rank-constrained fit of centered contrasts. Use the calibration to
        # set acceleration and velocity scales for a smoothness prior.
        D = torch.eye(p*l,dtype=m.dtype)
        v = torch.diff(D,dim=0)
        a = torch.diff(v,dim=0)
        vvar = (v @ K @ v.T).diagonal().mean()
        avar = (a @ K @ a.T).diagonal().mean()

        def estimate(u):
            unit = torch.nn.functional.normalize(u-u.mean(1,keepdim=True),dim=1)
            return unit.mT @ unit,(m[:,None]+l**.5*s[:,None]*unit).flatten(0,1)

        k = p-w+1
        def loss(v):
            var = torch.from_numpy(v).requires_grad_()
            u = var[k:].view_as(init)
            b,x = estimate(u)
            z = windows(b,m,s,w)
            pred = self(scanner(z,record['mixing'],record['nuisance']+var[:k].sigmoid()[:,None,None]*record['motion']))
            err = sum((y[k]-t).square().sum() for y,k,t in zip(pred,masks,ys))
            dx = torch.diff(x/amp,dim=0)
            prior = .35*dx.square().sum()/vvar + torch.diff(dx,dim=0).square().sum()/avar
            value = .5*(err/record['sigma']**2 + prior + var[:k].square().sum() + ((x[::l]-pilot)/eps).square().sum())
            value.backward()
            return value.item(),var.grad.numpy().ravel()

        fit = minimize(loss,np.r_[np.zeros(k),init.numpy().ravel()],jac=True,method='L-BFGS-B',
                       options={'maxiter':360,'maxcor':20})
        return estimate(torch.from_numpy(fit.x[k:]).view_as(init))[0], torch.from_numpy(fit.x[:k]).sigmoid()
