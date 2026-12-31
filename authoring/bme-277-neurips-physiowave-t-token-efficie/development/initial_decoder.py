    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        from scipy.fft import dct, idct
        b,c,t = x.shape
        l = self.patch_len
        if b<4:
            return x.copy(), (~missing).astype('f')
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

        # Estimate sensor floor above the physiological passband.
        noise2 = np.median(ms(spec[:,:,90:])[obs>0])
        power = ms(raw)
        # Suppress patches with broadband bursts or narrow, steep pops.
        slope = ms(np.diff(pack(features),axis=-1))
        hf = ms(spec[:,:,80:])
        w = obs/(1+(hf/(2*noise2))**4 + (power/3)**3 + (slope/2)**3)
        sub = spec[:,:,:72]
        cov = (sub@tr(sub))/l
        def basis(w):
            ww = w[:,:,None]*w[:,None,:]
            return (cov*ww).sum(0)/ww.sum(0).clip(.1)
        M = basis(w)
        vals,U = np.linalg.eigh(M)
        rank = np.clip((vals>.24).sum(),4,8)
        A = U[:,-rank:]
        eye = np.eye(rank)

        # Robust alternating fit to channel cross-products. All row estimates
        # within a patch share a design. Correct residual energy for leverage.
        for step in range(15):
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
        # Estimate hidden corruption energy relative to the sensor floor.
        residual = ms(raw-idct(pred*attenuation,norm='ortho'))
        h = (tr(G)*A).sum(-1)
        contamination = (residual-noise2-var_local*(1-h)).clip(0)
        contamination = np.where(contamination<.024,0,contamination)
        trust = obs/(1+contamination/.55**2)
        return unpack(restored).reshape(x.shape).clip(-10,10), unpack(trust)[...,0]
