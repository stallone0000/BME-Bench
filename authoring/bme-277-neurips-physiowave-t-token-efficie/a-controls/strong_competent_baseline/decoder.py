    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        """Robust iterative truncated PCA completion with group outliers and frequency shrinkage."""
        from scipy.fft import dct,idct
        b,c,t=x.shape
        def blocks(z):
            return z.reshape(b,c,8,-1).transpose(0,2,1,3).reshape(-1,c,self.patch_len)
        def back(z):
            return z.reshape(b,8,c,-1).transpose(0,2,1,3)
        raw=blocks(x.astype(float))
        valid=~missing.transpose(0,2,1).reshape(-1,c)
        def power(z):
            return np.mean(z*z,axis=-1)
        s=dct(raw,norm='ortho')
        obs=valid.astype(float)
        l=self.patch_len
        spec=s
        unpack=back
        pack=blocks
        slope=None
        def fit(spec,obs,slope):
            valid=obs>0
            hf=power(spec[:,:,82:])
            sigma2=np.median(hf[valid])
            j=np.arange(self.patch_len)
            filt=1/(1+(j/42)**12)
            filtered=spec*filt
            # Pairwise robust covariance initialization and effective model order.
            w=valid/(1+(hf/(2*sigma2))**4+(power(spec)/3)**3)
            gram=(filtered@filtered.transpose(0,2,1))/self.patch_len
            cov=(gram*w[:,:,None]*w[:,None,:]).sum(0)/(w.T@w).clip(1)
            eig,U=np.linalg.eigh(cov)
            k=np.clip(np.sum(eig>.34),4,8)
            U=U[:,-k:]
            eye=np.eye(k)
            sub=filtered[:,:,:65]
            # Fit spatial scores with iteratively reweighted ridge and refit the
            # principal components to winsorized, provisionally completed data.
            for step in range(24):
                proj=w[:,None,:]*U.T
                G=np.linalg.inv(proj@U+.006*eye)@proj
                z=U@(G@sub)
                h=(G.transpose(0,2,1)*U).sum(-1)
                err=power(sub-z)*65/self.patch_len
                var=np.median((err/np.maximum(1-h,.15))[valid])
                scale=max(.38*.89**step,1.65*np.sqrt(var))
                robust=np.minimum(1,scale/np.sqrt(err.clip(1e-9)/np.maximum(1-h,.15)))
                w=valid*robust**3/(1+(hf/(2*sigma2))**4)
                completed=z+w[:,:,None]*(sub-z)
                cov=(completed@completed.transpose(0,2,1)).sum(0)
                U=np.linalg.eigh(cov)[1][:,-k:]
            return U,w,sigma2,var,eye,k

        ncal=12*8
        anchor=c*2//3
        base,weights,floor,_,_,k=fit(spec[:ncal],obs[:ncal],None)
        delay=np.zeros((b,c),int)
        d=l//12
        center=slice(d,l-d)
        ids=np.arange(l)[None,None,:]
        def synchronize():
            # Shift within each packet. Preserve packet loss and contact labels.
            index=ids+np.repeat(delay,8,0)[:,:,None]
            return np.take_along_axis(raw,np.where(index<0,-index,np.where(index>=l,2*l-2-index,index)),axis=2)

        # Predict satellite leads from synchronous channels using the calibrated
        # covariance and robust ridge. Align by normalized correlation.
        ref=base[:anchor]
        w=obs[:,:anchor]/(1+(power(raw[:,:anchor])/2.5)**3+(power(spec[:,:anchor,82:])/(2*floor))**3)
        for _ in range(5):
            M=w[:,None]*ref.T
            codes=np.linalg.inv(M@ref+.05*np.eye(k))@(M@raw[:,:anchor])
            err=power(raw[:,:anchor]-ref@codes)
            w=obs[:,:anchor]*np.minimum(1,.11/err.clip(1e-9))**1.5
        guide=(base[anchor:]@codes)[:,:,center]
        sat=raw[:,anchor:]
        def smooth(z):
            return idct(dct(z,norm='ortho')/(1+(np.arange(l)/39)**10),norm='ortho')
        sat=smooth(sat)
        # Sum of packet correlations, downweight weak or high-power traces.
        votes=[]
        for h in range(2*d+1):
            seg=sat[:,:,h:h+l-2*d]
            corr=(seg*guide).mean(-1)/np.sqrt((power(seg)+.05)*(power(guide)+.05))
            votes.append(corr.reshape(b,8,-1).sum(1))
        delay[12:,anchor:]=np.argmax(votes,axis=0)[12:]-d
        # Parabolic sub-sample refinement on the measured cost profile.
        surface=-np.array(votes)
        u=np.argmin(surface,axis=0)
        ix=np.indices(u.shape)
        left,mid,right=[surface[(u+v).clip(0,2*d),ix[0],ix[1]] for v in (-1,0,1)]
        frac=(.5*(left-right)/(left+right-2*mid).clip(1e-10)).clip(-.5,.5)
        lag=delay.astype(float)
        lag[12:,anchor:]+=np.where((u>0)&(u<2*d),frac,0)[12:]
        s=spec=dct(synchronize(),norm='ortho')
        U,w,sigma2,var,eye,k=fit(spec,obs,None)
        filtered=s/(1+(np.arange(l)/42)**12)
        proj=w[:,None,:]*U.T
        G=np.linalg.inv(proj@U+.006*eye)@proj
        pred=U@(G@filtered)
        # Adaptive Wiener blend of trustworthy local measurements with the common modes.
        local=max(.003,var-sigma2*40/self.patch_len)
        mix=local/(local+sigma2*35/self.patch_len)
        j=np.arange(l)
        out=pred+w[:,:,None]*mix*(filtered-pred)/(1+(j/34)**10)
        e=power(idct(s-pred,norm="ortho")[:,:,center])
        contamination=(e-sigma2-local).clip(0)
        q=valid/(1+np.where(contamination<.022,0,contamination)/.55**2)
        # Correct edge extrapolation from adjacent reliable packets. Use
        # spatial estimates when the adjacent packet is unavailable.
        pos=np.arange(t)[None,None,:]+delay[...,None]
        adj=blocks(np.take_along_axis(x,pos.clip(0,t-1),axis=2))
        ok=np.repeat(back(q)[...,0],l,axis=2)
        conf=blocks(np.take_along_axis(ok,pos.clip(0,t-1),axis=2)*((pos>=0)&(pos<t)))
        inside=ids+np.repeat(delay,8,0)[:,:,None]
        outside=(inside<0)|(inside>=l)
        border=np.where(conf>.84,adj,idct(pred,norm='ortho'))
        filled=np.where(outside,border,synchronize())
        filtered=dct(filled,norm='ortho')/(1+(j/42)**12)
        pred=U@(G@filtered)
        out=pred+w[:,:,None]*mix*(filtered-pred)/(1+(j/34)**10)
        return back(idct(out,norm='ortho')).reshape(x.shape).clip(-10,10),back(q)[...,0], lag
