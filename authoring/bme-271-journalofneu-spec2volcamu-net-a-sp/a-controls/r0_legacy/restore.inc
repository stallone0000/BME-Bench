        from scipy.ndimage import gaussian_filter1d
        from scipy.linalg import eigh
        n,e,f,t = power.shape
        s = len(spectra)
        x = np.nan_to_num(power.transpose(0,3,1,2).reshape(-1,e,f)).astype(float)
        x -= x.mean(2,keepdims=True)
        available = np.isfinite(power.transpose(0,3,1,2).reshape(x.shape)[:,:,0])
        # Detect broadband lead transients and estimate channel noise.
        rough = np.sqrt((np.diff(x,n=2,axis=2)**2).mean(2)/6)
        sd = np.nanmedian(np.where(available,rough,np.nan),0).clip(.08,.4)
        good = available & (rough < 4*sd)
        data = (x*good[:,:,None]).reshape(len(x),-1)
        D = lead.T[:,:,None]*(spectra-spectra.mean(1,keepdims=True))[:,None,:]
        D = D.reshape(s,-1).astype(float)
        # Learn coherent nuisance components from regression residuals.
        clean = data.copy()
        for j in range(3):
            P = np.eye(e*f)-np.linalg.pinv(D)@D
            resid = clean@P
            cov = resid.T@resid/len(x)
            val,V = eigh(cov,subset_by_index=[e*f-10,e*f-1])
            U = V[:,val>max(.18,val[0]*3)]
            nuisance = np.linalg.lstsq(resid@U,clean,rcond=.001)[0]
            B = np.vstack([D,nuisance])
            fit = clean@np.linalg.pinv(B)@B
            clean = np.where(good[:,:,None],x,fit.reshape(x.shape)).reshape(data.shape)
        # Electrode-level Huber IRLS including source and interference terms.
        k = len(B)
        view = B.reshape(k,e,f)
        gram = np.einsum('ief,jef->eij',view,view).reshape(e,-1)
        base = good/sd**2
        w = base
        for j in range(5):
            lhs = (w@gram).reshape(-1,k,k)+np.diag([4.]*s+[.5]*(k-s))
            rhs = (x*w[:,:,None]).reshape(len(x),-1)@B.T
            a = np.linalg.solve(lhs,rhs[:,:,None])[:,:,0]
            err = x-(a@B).reshape(x.shape)
            r = np.sqrt((err**2).mean(2))
            w = base*np.minimum(1,1.5*sd/(r+1e-8))
        z = a[:,:s].reshape(n,t,s).transpose(0,2,1)
        return gaussian_filter1d(z,.55,axis=2).clip(-2,2)
