    def refine(self, data, pull, push):
        from scipy.ndimage import gaussian_filter, distance_transform_edt
        import torch.nn.functional as F
        torch.set_num_threads(1)
        shape = data.shape[2:]
        warp = self.transformer
        mask = data[:,2:]
        scan = data[:,:2].numpy()[0]
        # Recover approximate common attenuation units using air and bulk tissue.
        calibrated = []
        for img in scan:
            lo = np.percentile(img, 20)
            hi = np.percentile(img, 89)
            calibrated.append(np.clip((img-lo)/(hi-lo+.001),0,1.55))
        scan = np.stack(calibrated)
        axes = [torch.linspace(-1,1,n) for n in shape]
        # Separable low-frequency space plus unconstrained linear strain.
        def basis(axis, n):
            freq = torch.arange(2,n)
            return torch.linalg.qr(torch.cat([torch.ones(len(axis),1), axis[:,None],
                              torch.cos((axis[:,None]+1)*freq*1.57079633)],1)).Q*len(axis)**.5
        def expand(c, B):
            a,b,d = B
            p = torch.einsum('cijk,xi->cxjk',c,a)
            p = torch.einsum('cxjk,yj->cxyk',p,b)
            return (p @ d.T)[None]
        def smooth(array,s):
            return torch.from_numpy(gaussian_filter(array,(0,s,s,s)))[None]
        def fit(v,n,s,nit,reg):
            B = [basis(x,n) for x in axes]
            m = min(shape[0], 18 if n<6 else 24)
            scale = (shape[0]-1)/(m-1)
            grid = torch.stack(torch.meshgrid(*[torch.linspace(-1,1,m)]*3,indexing='ij'),-1).flip(-1)
            P = [F.interpolate(b.T[None],size=m,mode='linear',align_corners=True)[0].T for b in B]
            base = F.interpolate(v.expand(1,3,*shape),size=(m,)*3,mode='trilinear',align_corners=True)
            c = torch.zeros(3,n,n,n,requires_grad=True)
            photo = torch.zeros(5,requires_grad=True)
            opt = torch.optim.LBFGS([c,photo],lr=1,max_iter=nit,line_search_fn='strong_wolfe',
                                    tolerance_change=1e-8,history_size=12)
            reliability = 1-mask
            reliability = smooth(reliability.numpy()[0],s)
            sig = smooth(scan*(1-mask[0].numpy()),s)/(reliability+.001)
            imgs = torch.stack([sig[0],reliability[0]],1)
            def closure():
                opt.zero_grad()
                u = base+expand(c,P)
                shift = u[0].flip(0).movedim(0,-1)/(shape[0]-1)
                mid = F.grid_sample(imgs,torch.stack([grid+shift,grid-shift]),padding_mode="border",align_corners=True)
                gain, bias, bx, by, bz = photo*.24
                corrected = (1+gain)*mid[1,0]+bias+bx*grid[...,2]+by*grid[...,1]+bz*grid[...,0]
                delta = mid[0,0]-corrected.clamp_min(0.)
                q = (mid[:,1].amin(0)**10)
                robust = ((delta**2+.012)**.5-.1095445)
                # penalize curvature, leaving affine strain nearly free
                cost = (q*robust).mean()+.0001*photo.square().sum()
                for i in (2,3,4):
                    g = u.diff(dim=i)/scale
                    cost = cost+reg*(g.diff(dim=i).square().mean()/scale**2+.002*g.square().mean())
                    for j in range(2,i):
                        cost = cost+reg*1.5*g.diff(dim=j).square().mean()/scale**2
                (cost*1000).backward()
                return cost*1000
            opt.step(closure)
            return (v+expand(c,B)).detach()
        field = (pull-push)*.5
        initial = field.mean((2,3,4),keepdim=True)
        v = fit(initial,2,1.3,18,.1)
        v = fit(v,5,.9,31,.45)
        v = fit(v,7,.54,38,.85)
        # Evaluate the implicit midpoint map on the fixed grid.
        target = v
        for _ in range(4):
            target = warp(v,target*.5)
        # Constrain local translations on each native and mapped lesion support.
        for roi in (mask[:,1:],warp(mask[:,:1],target)):
            active = roi[0,0].numpy()>.32
            if not active.any():
                continue
            dist = distance_transform_edt(~active)
            weight = torch.from_numpy(np.exp(-.19*np.maximum(dist-.56,0)**2).astype('f'))[None,None]
            mean = (target*roi).sum((2,3,4),keepdim=True)/(roi.sum()+1e-6)
            target = weight*mean+(1-weight)*target
        # Factor the correction relative to the recurrent field. Re-evaluate
        # the actual composed map to absorb integration/interpolation defects.
        residual = target + warp(push,target)
        vel = residual
        for _ in range(3):
            err = self.integrate(vel)-residual
            vel = vel-.8*err
        pred,inv = self.advance(pull,push,vel)
        delta = target-pred
        small = delta
        for _ in range(3):
            small = target-warp(pred,small)
        # Project residual reverse strain on native material points.
        movable = mask[0,0].numpy()>0
        if movable.any():
            weight = torch.tensor(np.exp(-.65*np.maximum(distance_transform_edt(~movable)-1.,0)**2),dtype=torch.float32)
            for _ in range(2):
                f,b = self.advance(pred,inv,small)
                drift = b - b[:,:,movable].mean(-1)[:,:,None,None,None]
                small = small + .9*warp(drift*weight,f)
        return vel, small
