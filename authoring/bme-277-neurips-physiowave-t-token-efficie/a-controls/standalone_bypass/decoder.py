    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        """Robust iterative truncated PCA completion with group outliers and frequency shrinkage."""
        from scipy.fft import dct,idct
        b,c,t=x.shape
        self.patch_len=t//8
        def blocks(z):
            return z.reshape(b,c,8,-1).transpose(0,2,1,3).reshape(-1,c,self.patch_len)
        def back(z):
            return z.reshape(b,8,c,-1).transpose(0,2,1,3)
        raw=blocks(x.astype(float))
        valid=~missing.transpose(0,2,1).reshape(-1,c)
        def power(z):
            return np.mean(z*z,axis=-1)
        s=dct(raw,norm='ortho')
        hf=power(s[:,:,82:])
        sigma2=np.median(hf[valid])
        j=np.arange(self.patch_len)
        filt=1/(1+(j/42)**12)
        filtered=s*filt
        # Pairwise robust covariance initialization and effective model order.
        w=valid/(1+(hf/(2*sigma2))**4+(power(raw)/3)**3)
        gram=(filtered@filtered.transpose(0,2,1))/self.patch_len
        cov=(gram*w[:,:,None]*w[:,None,:]).sum(0)/(w.T@w).clip(1)
        eig,U=np.linalg.eigh(cov)
        k=np.clip(np.sum(eig>.25),4,8)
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
        proj=w[:,None,:]*U.T
        G=np.linalg.inv(proj@U+.006*eye)@proj
        pred=U@(G@filtered)
        # Adaptive Wiener blend of trustworthy local measurements with the common modes.
        local=max(.003,var-sigma2*40/self.patch_len)
        mix=local/(local+sigma2*35/self.patch_len)
        out=pred+w[:,:,None]*mix*(filtered-pred)/(1+(j/34)**10)
        e=power(s-pred)
        contamination=(e-sigma2-local).clip(0)
        q=valid/(1+np.where(contamination<.022,0,contamination)/.55**2)
        return back(idct(out,norm='ortho')).reshape(x.shape).clip(-10,10),back(q)[...,0], np.zeros(x.shape[:2])
