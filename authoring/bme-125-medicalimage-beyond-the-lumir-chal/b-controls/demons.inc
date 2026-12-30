        import numpy as np
        from scipy.ndimage import gaussian_filter
        def smooth(x,sigma):
            return torch.from_numpy(gaussian_filter(x.numpy(),(0,0,*(sigma if isinstance(sigma,tuple) else (sigma,)*3))))
        x=torch.cat([fixed,moving])
        mask=(x>0).float()
        mass=smooth(mask,3).clamp_min(.02)
        mean=smooth(x,3)/mass
        std=(smooth(x*x,3)/mass-mean.square()).clamp_min(.012).sqrt()
        feats=torch.cat([mask*(x-mean)/std,1.6*mask],dim=1)
        for blur,fluid,elastic,steps in [(1.8,2.6,.65,20),(.9,1.9,.48,22),(.35,1.45,.38,20)]:
            pair=smooth(feats,blur)
            for _ in range(steps):
                h=torch.cat([-v,v])/8
                for _ in range(2):
                    h=h+self.transformer(h,h)
                f,m=self.transformer(pair,h).chunk(2)
                d=f-m
                g=torch.stack(torch.gradient((f+m)/2,dim=(2,3,4)),dim=2)
                force=(g*d.unsqueeze(2)).sum(1)
                norm=g.square().sum((1,2))+d.square().sum(1)+.005
                dv=smooth(force,fluid)/smooth(norm[:,None],fluid)
                v=smooth(v+.9*dv,elastic)
