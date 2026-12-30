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
        f0=torch.nn.functional.normalize(init,dim=1)
        R0=windows(f0.mT@f0,avg,dev,D)
        levels=avg.new_tensor([.025,.06,.15,.32,.54,.79])
        cov=torch.stack([scanner(R0,record['mixing'],record['nuisance']+a*record['motion']) for a in levels])
        bits=(torch.arange(128)[:,None] >> torch.arange(8)) & 1
        signs=(1-2*bits).repeat_interleave(2,1).double()
        masks=signs[:,:,None]*signs[:,None,:]
        candidates=(cov[:,None]*masks[:,None]).flatten(0,1).transpose(0,1)
        # Batched independent frames through both complete, nonlinear stages.
        def isolated(x):
            fine=self.stage(self.point(x[:,None,:,:,None]),4)
            coarse=self.stage(self.merge(fine.permute(0,4,1,2,3)),2)
            return torch.cat((fine[...,0].flatten(1),coarse[...,:2].flatten(1)),1)
        def pack(x):
            return torch.cat([v.flatten(1) for v in x],1)
        dictionary=torch.cat([isolated(chunk) for chunk in candidates.flatten(0,1).split(96)]).view(k,-1,384)
        target=pack(obs).nan_to_num()
        valid_mask=pack(valid)
        index=torch.arange(k)
        def retrieve(y):
            return ((dictionary-y[:,None]).square()*valid_mask[:,None]).sum(2).argmin(1)
        def energy(x):
            return ((pack(self(x))-target).square()*valid_mask).sum()
        choice=retrieve(target)
        field=candidates[index,choice]
        best=energy(field)
        # Re-estimate the interference between frames, then update single frames.
        for _ in range(5):
            proposal=retrieve(target-pack(self(field))+dictionary[index,choice])
            for j in torch.where(proposal!=choice)[0]:
                new=field.clone()
                new[j]=candidates[j,proposal[j]]
                err=energy(new)
                if err<best:
                    best,field=err,new
                    choice[j]=proposal[j]
        for _ in range(2):
            for j in range(k):
                for g in range(8):
                    trial=int(choice[j]) ^ ((1<<g) if g<7 else 127)
                    new=field.clone()
                    new[j]=candidates[j,trial]
                    err=energy(new)
                    if err<best:
                        best,field=err,new
                        choice[j]=trial
        orient=masks[choice%128]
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
        params = torch.cat([levels[choice//128],init.flatten()]).numpy()
        for jitter,steps in [(.001,200),(0,350)]:
            precision = torch.linalg.inv(K+jitter*torch.eye(M,dtype=avg.dtype))
            fit = scipy.optimize.minimize(cost,params,method='L-BFGS-B',jac=True,
                bounds=[(0,1)]*k+[(None,None)]*init.numel(),options={'maxiter':steps,'maxcor':25})
            params = fit.x
        F,h = unpack(torch.from_numpy(params))
        return F.mT@F,h
