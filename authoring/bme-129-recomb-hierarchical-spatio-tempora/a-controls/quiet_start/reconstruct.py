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
        # Conditional Gaussian predictor, followed by a discrete sign search.
        f0 = torch.nn.functional.normalize(init,dim=1)
        base = scanner(windows(f0.mT@f0,avg,dev,D),record['mixing'],
                       record['nuisance']+.03*record['motion'])
        bits = (torch.arange(128)[:,None] >> torch.arange(8)) & 1
        patterns = (1-2*bits).repeat_interleave(2,1).double()
        masks = patterns[:,:,None]*patterns[:,None,:]
        def residual(q):
            return sum((a-b).nan_to_num().square().flatten(1).sum(1)
                       for a,b in zip(self(base*q),obs))
        # Minimize conditional frame losses with the other frames initialized
        # to the sign-averaged expectation, then do greedy single-pair moves.
        orient = masks.mean(0).repeat(k,1,1)
        for parity in range(2):
            trials = []
            for mask in masks:
                q = orient.clone()
                q[parity::2] = mask
                trials.append(residual(q)[parity::2])
            orient[parity::2] = masks[torch.stack(trials).argmin(0)]
        best = residual(orient).sum()
        for sweep in range(2):
            changed = False
            for j in range(k):
                for g in range(8):
                    flip = avg.new_ones(16)
                    flip[2*g:2*g+2] = -1
                    q = orient.clone()
                    q[j] *= flip[:,None]*flip[None,:]
                    loss = residual(q).sum()
                    if loss < best:
                        orient,best,changed = q,loss,True
            if not changed:
                break
        def unpack(v):
            factors = contrast @ torch.nn.functional.normalize(v[k:].view_as(init),dim=1)
            return factors, v[:k]
        def cost(v):
            t = torch.tensor(v,requires_grad=True)
            factors,h = unpack(t)
            x = avg[:,None]+L**.5*dev[:,None]*factors
            z = x.reshape(M,N)/amp
            prior = ((precision@z)*z).sum()+((x[:,0]-pilot)/record['pilot_sd']).square().sum()
            R = windows(factors.mT@factors,avg,dev,D)
            Y = self(scanner(R,record['mixing'],record['nuisance']+h[:,None,None]*record['motion'])*orient)
            loss = prior + sum(((a[m]-b[m])/record['sigma']).square().sum() for a,b,m in zip(Y,obs,valid))
            loss.backward()
            return loss.item(),t.grad.numpy()
        params = torch.cat([avg.new_full((k,),.03),init.flatten()]).numpy()
        for jitter,steps in [(.001,200),(0,350)]:
            precision = torch.linalg.inv(K+jitter*torch.eye(M,dtype=avg.dtype))
            fit = scipy.optimize.minimize(cost,params,method='L-BFGS-B',jac=True,
                bounds=[(0,1)]*k+[(None,None)]*init.numel(),options={'maxiter':steps,'maxcor':25})
            params = fit.x
        F,h = unpack(torch.from_numpy(params))
        return F.mT@F,h
