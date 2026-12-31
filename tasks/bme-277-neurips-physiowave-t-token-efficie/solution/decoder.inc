    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        from scipy.fft import dct, idct
        b,c,t = x.shape
        l = self.patch_len
        if b<4:
            return x.copy(), (~missing).astype('f'), np.zeros((b,c))
        def pack(a):
            return a.reshape(b,c,8,-1).transpose(0,2,1,3).reshape(b*8,c,-1)
        def unpack(a):
            return a.reshape(b,8,c,-1).transpose(0,2,1,3)
        obs = (~pack(missing)[:,:,0]).astype(float)
        raw = pack(x.astype(float))
        spec = dct(raw, norm='ortho')
        def ms(a):
            return np.mean(a*a,axis=-1)
        def tr(a):
            return a.swapaxes(-1,-2)

        slope = ms(np.diff(pack(features),axis=-1))
        def fit(spec,obs,slope):
            # Estimate sensor floor above the physiological passband.
            noise2 = np.median(ms(spec[:,:,90:])[obs>0])
            power = ms(spec)
            # Suppress patches with broadband bursts or narrow, steep pops.
            hf = ms(spec[:,:,80:])
            w = obs/(1+(hf/(2*noise2))**4 + (power/3)**3 + (slope/2)**3)
            sub = spec[:,:,:72]
            cov = (sub@tr(sub))/l
            def basis(w):
                ww = w[:,:,None]*w[:,None,:]
                return (cov*ww).sum(0)/ww.sum(0).clip(.1)
            M = basis(w)
            vals,U = np.linalg.eigh(M)
            # Compare model orders by trimmed predictive error after
            # leaving each observed electrode out of its own prediction.
            def candidate(rank, w):
                A = U[:,-rank:]
                eye = np.eye(rank)

                # Robust alternating fit to channel cross-products. All row estimates
                # within a patch share a design. Correct residual energy for leverage.
                for step in range(18):
                    W = A.T[None]*w[:,None]
                    G = np.linalg.inv(W@A + .004*eye)@W
                    cross = cov@tr(G)
                    latent = G@cross
                    res = np.diagonal(cov,axis1=1,axis2=2) - ((2*cross-A@latent)*A).sum(-1)
                    h = (A*tr(G)).sum(-1)
                    loo = res.clip(0)/np.maximum(.15,1-h)**2
                    var = np.median((loo*(1-h))[obs>0])
                    cutoff = max(1.9*var, .13*.78**step)
                    excess = (loo-var/np.maximum(.15,1-h)).clip(0)
                    # Model narrow-band contamination and broadband electromyography separately.
                    w = obs/(1+(excess/cutoff)**2 + (hf/(2*noise2))**5)
                    left = np.einsum('pc,pij->cij',w,latent)
                    right = (cross*w[:,:,None]).sum(0)
                    A = np.linalg.solve(left+.001*eye,right[...,None])[...,0]
                    A = np.linalg.qr(A)[0]

                score=np.quantile(loo[obs>0],.57)
                return score, (A,w,noise2,var,eye,rank)
            return min((candidate(k,w) for k in range(5,8)),key=lambda pair:pair[0])[1]

        ncal=12*8
        anchor=c*2//3
        base,weights,floor,_,_,k=fit(spec[:ncal],obs[:ncal],slope[:ncal])
        delay=np.zeros((b,c),int)
        d=l//12
        center=slice(d,l-d)
        ids=np.arange(l)[None,None,:]
        def synchronize():
            # Shift within each packet. Preserve packet loss and contact labels.
            index=ids+np.repeat(delay,8,0)[:,:,None]
            return np.take_along_axis(raw,np.where(index<0,-index,np.where(index>=l,2*l-2-index,index)),axis=2)

        # Solve for source courses using only the locked array initially.
        # Re-estimate packet inliers and phase from progressively aligned leads.
        filt=1/(1+(np.arange(l)/37)**12)
        smooth=idct(spec*filt,norm='ortho')
        for iteration in range(3):
            z=synchronize()
            v=obs/(1+(ms(z)/3)**3+(ms(spec[:,:,80:])/(2*floor))**4)
            if not iteration:
                v[:,anchor:]=0
            for r in range(7):
                M=v[:,None]*base.T
                H=np.linalg.inv(M@base+.035*np.eye(k))@M
                guide=base@(H@z)
                h=(tr(H)*base).sum(-1)
                err=ms((z-guide)[:,:,center])/np.maximum(.12,1-h)
                v=obs/(1+(err/max(.09,.35*.65**r))**3)
                if not iteration:
                    v[:,anchor:]=0
            guide=base@(H@idct(dct(z,norm="ortho")*filt,norm="ortho"))
            detrend=guide[:,anchor:,center]
            # Remove self-leverage before comparing discrete delay hypotheses.
            leverage=h[:,anchor:,None]
            detrend=(detrend-leverage*idct(dct(z,norm="ortho")*filt,norm="ortho")[:,anchor:,center])/np.maximum(.08,1-leverage)
            sat=smooth[:,anchor:]
            costs=[]
            for off in range(2*d+1):
                seg=sat[:,:,off:off+l-2*d]
                err=ms(seg-detrend)
                costs.append(np.log(.012+err).reshape(b,8,-1).sum(1))
            delay[12:,anchor:]=np.argmin(costs,axis=0)[12:]-d
        # Parabolic sub-sample refinement on the measured cost profile.
        surface=np.array(costs)
        u=np.argmin(surface,axis=0)
        ix=np.indices(u.shape)
        left,mid,right=[surface[(u+v).clip(0,2*d),ix[0],ix[1]] for v in (-1,0,1)]
        frac=(.5*(left-right)/(left+right-2*mid).clip(1e-10)).clip(-.5,.5)
        lag=delay.astype(float)
        lag[12:,anchor:]+=np.where((u>0)&(u<2*d),frac,0)[12:]
        def interpolate(data,offset):
            idx=(np.arange(t)+offset[...,None]).clip(0,t-1)
            lo=idx.astype(int)
            f=idx-lo
            return pack((1-f)*np.take_along_axis(data,lo,axis=2)
                       + f*np.take_along_axis(data,np.minimum(lo+1,t-1),axis=2))
        z=interpolate(x,lag)
        # Fit the spatial model on the common support of every sensor.
        inner=z[:,:,center]
        spec=dct(inner,norm='ortho')
        A,w,noise2,var,eye,rank=fit(spec,obs,slope)
        # Translate measurements and reliability together to the master clock.
        index=np.arange(t)[None,None,:]+delay[...,None]
        def remap(data):
            return pack(np.take_along_axis(data,index.clip(0,t-1),axis=2))
        # Reject interpolation across differing packet support.
        crossed=((index%l==0)&((lag-delay)[...,None]<0))|((index%l==l-1)&((lag-delay)[...,None]>0))
        z=np.where(pack(crossed),remap(x),z)
        weight=remap(np.repeat(unpack(w)[...,0],l,axis=-1))*pack((index>=0)&(index<t))
        aligned=z.copy()
        # At a packet edge different sensors cross at different samples.
        # Solve weighted normal equations in each resulting support pattern.
        boundary=np.r_[0:d,l-d:l]
        v=weight[:,:,boundary].transpose(0,2,1)
        op=A.T*v[:,:,None,:]
        edge=np.linalg.solve(op@A+.009*eye,op@z[:,:,boundary].transpose(0,2,1)[...,None])
        edge=(A@edge)[...,0].transpose(0,2,1)
        aligned[:,:,boundary]=edge+(z[:,:,boundary]-edge)*weight[:,:,boundary]
        spec=dct(aligned,norm='ortho')
        # Band-dependent shrinkage of spatial innovations.
        W = A.T[None]*w[:,None]
        G = np.linalg.inv(W@A + .005*eye)@W
        pred = A@(G@spec)
        j = np.arange(l)
        shape = 1/(1+(j/36)**10)
        shape += .05/(1+(j/67)**10)
        var_local = max(.003, var-noise2*72/l)
        local = var_local*l*shape/shape.sum()
        gain = local/(local+noise2)
        # Cross-sensor predictor with extra attenuation near the noise floor.
        ref_power = (pred**2).mean(axis=(0,1))
        floor = (noise2+local)*rank/w.sum(1).mean()
        smooth = np.convolve(ref_power,np.ones(5)/5,'same')
        attenuation = np.clip(1-floor/np.maximum(smooth,1e-8),.03,1)
        attenuation[0:25] = 1
        attenuation *= 1/(1+(j/43)**12)
        estimate = pred*attenuation + (spec-pred)*gain*w[:,:,None]
        restored = idct(estimate,norm='ortho')
        restored[:,:,boundary]=idct(spec*attenuation,norm='ortho')[:,:,boundary]
        # Estimate hidden corruption energy relative to the sensor floor.
        mapped = unpack(restored).reshape(x.shape)
        recon = interpolate(mapped,-lag)
        residual = ms(raw-recon)
        h = (tr(G)*A).sum(-1)
        contamination = (residual-noise2-var_local*(1-h)).clip(0)
        contamination = np.where(contamination<.025,0,contamination)
        trust = obs/(1+contamination/.55**2)
        return unpack(restored).reshape(x.shape).clip(-10,10), unpack(trust)[...,0], lag
