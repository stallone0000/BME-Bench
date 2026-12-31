    def refine(self, data, pull, push):
        import torch.nn.functional as F
        from scipy.ndimage import gaussian_filter, distance_transform_edt
        torch.set_num_threads(1)
        shape = data.shape[2:]
        warp = self.transformer
        masks = data[0,2:].numpy()
        scans = data[0,:2].numpy()
        a,b = np.percentile(scans,[18,89],axis=(1,2,3),keepdims=True)
        normalized = np.clip((scans-a)/(b-a+1e-5),0,1.5).astype('f')
        def resize(u,s):
            return F.interpolate(u,size=s,mode='trilinear',align_corners=True)
        estimate = ((pull-push)*.5).mean((2,3,4),keepdim=True)
        for n,m,sigma,steps in ((3,16,1.25,32),(6,20,.8,45),(10,24,.45,55)):
            grid = torch.stack(torch.meshgrid(*[torch.linspace(-1,1,m)]*3,indexing='ij'),-1).flip(-1)
            weight = gaussian_filter(1-masks,(0,sigma,sigma,sigma))
            signal = gaussian_filter(normalized*(1-masks),(0,sigma,sigma,sigma))/(weight+.001)
            image = torch.from_numpy(np.stack([signal,weight],1))
            ref = resize(image,m)
            lattice = resize(estimate,n).detach().requires_grad_()
            optim = torch.optim.LBFGS([lattice],max_iter=steps,history_size=15,line_search_fn='strong_wolfe')
            def closure():
                optim.zero_grad()
                u = resize(lattice,m)
                shift = u[0].flip(0).movedim(0,-1)*(2/(shape[0]-1))
                # Joint forward and backward matching with opposite displacements.
                warped = F.grid_sample(image,torch.stack([grid+shift,grid-shift]),padding_mode='border',align_corners=True)
                valid = (warped[:,1]*ref[:,1].flip(0))**6
                err = warped[:,0]-ref[:,0].flip(0)
                loss = (valid*(torch.sqrt(err.square()+.01)-.1)).mean()
                protected = (1-valid.min(0).values)
                for ax in range(3):
                    grad = u.diff(dim=ax+2)*((m-1)/(shape[0]-1))
                    penalty = protected.narrow(ax,0,m-1)
                    loss = loss+((.045+.55*penalty)*grad.square()).mean()
                    loss = loss+.12*grad.diff(dim=ax+2).square().mean()
                (loss*1000).backward()
                return loss*1000
            optim.step(closure)
            estimate = lattice.detach()
        u = resize(estimate,shape)
        # Symmetric rigid core projection with smooth transition to deformable tissue.
        for mask in [data[:,3:],warp(data[:,2:3],u)]:
            core = mask[0,0].numpy()>.35
            if core.any():
                blend = torch.from_numpy(np.exp(-.23*distance_transform_edt(~core)**2).astype('f'))
                shift = u[:,:,core].mean(-1)[:,:,None,None,None]
                u = u + blend*(shift-u)
        v = u+warp(push,u)
        goal = v.clone()
        for _ in range(3):
            v = v+.75*(goal-self.integrate(v))
        residual = u-self.advance(pull,push,v)[0]
        return v,residual
