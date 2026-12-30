        import numpy as np
        from scipy import signal
        from scipy.ndimage import gaussian_filter1d as gf
        # Whiten the two chromaticity axes. Joint affine nuisance and pulse fit.
        Q = np.array([[-1.,2.,-1.],[1.,0.,-1.]])/np.sqrt([[6.],[2.]])
        data = (observation @ Q.T).transpose(1,0,2)
        G = sensitivity[:,:,None]*np.array([[1,0],[0,2],[0,1]])
        A = np.concatenate([Q@G,np.kron(np.c_[np.ones(len(position)),position],np.eye(2)).reshape(-1,2,6)],axis=2)
        m = len(data)
        w = np.ones(data.shape[:2])
        ATA = (A.transpose(0,2,1)@A).reshape(len(position),-1)
        ATy = np.einsum('ijk,tij->tik',A,data)
        for iteration in range(7):
            lhs = (w@ATA).reshape(m,8,8)
            rhs = np.einsum('ti,tij->tj',w,ATy)
            coef = np.linalg.solve(lhs,rhs[...,None])[...,0]
            err = data - (coef @ A.reshape(-1,8).T).reshape(data.shape)
            dist = np.linalg.norm(err,axis=2)
            scale = np.median(dist)+1e-9
            # Cauchy robust regression with temporally persistent ROI weights.
            w = 1/(1+(dist/(2*scale))**2)
            if iteration>=2:
                w *= np.minimum(1.,(2*scale/(gf(dist,4,axis=0)+1e-10))**2)
        red, blue = coef[:,:2].T
        normal = np.linalg.inv(lhs)[:,:2,:2]
        conf = 1/np.trace(normal,axis1=1,axis2=2)
        ratio = gf(red*blue*conf,36)/np.maximum(gf(blue**2*conf,36),1e-14)
        ratio = np.clip(ratio,.4,1.6)
        # GLS fusion under the estimated color ratio.
        vec = np.c_[ratio,np.ones(m)]
        gain = np.linalg.solve(normal,vec[...,None])[...,0]
        base = np.sum(gain*coef[:,:2],axis=1)/np.sum(gain*vec,axis=1)
        good = conf > .14*np.median(conf)
        base = np.interp(np.arange(m),np.flatnonzero(good),base[good])
        # Adaptive bandwidth retaining harmonics, zero phase.
        f,p = signal.welch(base,fs=30,nperseg=240,nfft=1024)
        f0 = f[np.argmax(p*((f>.65)&(f<2.8)))]
        sos = signal.butter(5,[.44,3.25*f0],fs=30,btype='bandpass',output='sos')
        x = signal.sosfiltfilt(sos,base)
        return np.array([ratio*x,2*x,x])
