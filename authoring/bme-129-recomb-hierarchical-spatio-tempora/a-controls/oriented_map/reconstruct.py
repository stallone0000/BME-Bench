    def reconstruct(self, record):
        import scipy.optimize
        from patch_embed import windows
        from acquisition import scanner
        avg, dev = record['mean'],record['sd']
        P,N = avg.shape
        L,D = record['length'],record['width']
        M = P*L
        K = record['kernel']
        pilot = record['pilot']
        J = torch.eye(M,dtype=avg.dtype).view(P,L,M)
        H = torch.vstack([J.mean(1),J[:,0]])
        amp = (avg.square()+dev.square()).mean(0).sqrt()
        C = H@K@H.T
        C.diagonal()[P:] += (record['pilot_sd']/amp.mean())**2
        guess = K @ H.T @ torch.linalg.solve(C,torch.vstack([avg,pilot]))
        contrast = torch.linalg.qr(torch.ones(L,1,dtype=avg.dtype),mode='complete').Q[:,1:]
        coeff = contrast.T @ guess.reshape(P,L,N)
        init = coeff/coeff.norm(dim=1,keepdim=True)*dev[:,None].sqrt()
        k = P-D+1
        obs = [record[q] for q in ['fine','coarse']]
        valid = [a.isfinite() for a in obs]
        def unpack(v):
            factors = contrast @ torch.nn.functional.normalize(v[k:].view_as(init),dim=1)
            return factors, v[:k]
        from itertools import product
        signs = K.new_tensor([[1,*v] for v in product((-1,1),repeat=7)]).repeat_interleave(2,1)
        flips = signs[:,:,None]*signs[:,None,:]
        factors = contrast @ torch.nn.functional.normalize(init,dim=1)
        R = windows(factors.mT@factors,avg,dev,D)
        base = scanner(R,record['mixing'],record['nuisance']+.5*record['motion'])
        def error(g):
            return sum(((a-b.nan_to_num()).square()*m).flatten(1).sum(1)
                       for a,b,m in zip(self(base*g),obs,valid))
        orientation = flips[torch.stack([error(g) for g in flips]).argmin(0)]
        def cost(v):
            t = torch.tensor(v,requires_grad=True)
            factors,h = unpack(t)
            x = avg[:,None]+L**.5*dev[:,None]*factors
            z = x.reshape(M,N)/amp
            prior = ((precision@z)*z).sum()+((x[:,0]-pilot)/record['pilot_sd']).square().sum()
            R = windows(factors.mT@factors,avg,dev,D)
            Y = self(scanner(R,record['mixing'],record['nuisance']+h[:,None,None]*record['motion'])*orientation)
            loss = prior + sum(((a[m]-b[m])/record['sigma']).square().sum() for a,b,m in zip(Y,obs,valid))
            loss.backward()
            return loss.item(),t.grad.numpy()
        params = torch.cat([avg.new_full((k,),.5),init.flatten()]).numpy()
        for jitter,steps in [(.001,200),(0,350)]:
            precision = torch.linalg.inv(K+jitter*torch.eye(M,dtype=avg.dtype))
            fit = scipy.optimize.minimize(cost,params,method='L-BFGS-B',jac=True,
                bounds=[(0,1)]*k+[(None,None)]*init.numel(),options={'maxiter':steps,'maxcor':25})
            params = fit.x
        F,h = unpack(torch.from_numpy(params))
        return F.mT@F,h
