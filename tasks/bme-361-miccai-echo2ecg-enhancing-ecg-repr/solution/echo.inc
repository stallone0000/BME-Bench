        angle, quality, ld, ad, ls, ass = views.transpose(2,0,1)
        # Work in inverse squared transverse radius. For a central section
        # this has only a constant and second angular harmonics.
        valid = ~pad
        design = np.stack([np.ones_like(angle), np.cos(2*angle), np.sin(2*angle)],2)
        prior = valid*(.2+quality**2)
        length = np.stack([ld, ls],2).clip(1)
        area = np.stack([ad, ass],2).clip(1)
        y = (np.pi*length/(2*area))**2
        y[pad] = 0
        y /= np.maximum(np.sum(y,axis=1,keepdims=True)/valid.sum(1)[:,None,None],1.e-10)
        w = prior
        for _ in range(6):
            xt = design.transpose(0,2,1)*w[:,None,:]
            beta = np.linalg.solve(xt@design+np.diag([.0001,.025,.025]),xt@y)
            fitted = (design@beta).clip(.35,2.5)
            residual = np.mean(abs(y/fitted-1),2)
            w = prior/(1+(residual/.053)**2)
        # Consensus eccentricity correction, preserving independent clip scale.
        ecc = np.sum((beta[:,1:]/beta[:,:1].clip(.2))**2,axis=1).clip(0,.55)
        planar = 8*area**2/(3*np.pi*length*1000)
        adjustment = fitted/beta[:,:1].clip(.2)/np.sqrt(1-ecc[:,None,:])
        v = planar*adjustment/(1-.09*(1-quality[:,:,None]))
        # Quality is a noisy proxy. Prefer well visualized longer sections.
        typical = np.nanmedian(np.where(valid,ld,np.nan),axis=1,keepdims=True)
        logit = np.log(w.clip(1e-9))+2*quality+5*(ld/typical-1)
        d = v[:,:,0].clip(46,285)
        s = np.clip(v[:,:,1],.13*d,.86*d)
        out = np.stack([logit.clip(-28,28),d,s],axis=2)
        out[pad] = 0
        return out
