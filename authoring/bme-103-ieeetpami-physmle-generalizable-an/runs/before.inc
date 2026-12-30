        import numpy as np
        from scipy.ndimage import gaussian_filter1d as smooth
        from scipy import signal

        r, g, b = observation.transpose(2, 1, 0)
        sr, sg, sb = sensitivity.T
        # Use two noise-whitened contrasts. The first is oxygen independent.
        y = np.stack((g-b, (g+b-2*r)/np.sqrt(3)), axis=-1)
        n, rows, _ = y.shape
        plane = np.column_stack((np.ones(rows), position))
        X = np.zeros((rows,2,8))
        X[:,0,:3] = X[:,1,3:6] = plane
        X[:,0,6] = 2*sg-sb
        X[:,1,6] = (2*sg+sb)/np.sqrt(3)
        X[:,1,7] = -2*sr/np.sqrt(3)
        gram = (X.transpose(0,2,1) @ X).reshape(rows,-1)
        rhs = np.einsum('tij,ijk->tik', y, X)
        def fit(w):
            lhs = (w @ gram).reshape(n,8,8)
            z = np.einsum('ti,tij->tj',w,rhs)
            beta = np.linalg.solve(lhs,z[...,None])[...,0]
            residual = y - (beta @ X.reshape(-1,8).T).reshape(y.shape)
            return beta, np.linalg.norm(residual,axis=2), lhs

        w = np.ones((n,rows))
        for step in range(6):
            beta, err, lhs = fit(w)
            scale = np.median(err,axis=1,keepdims=True)
            sigma = np.median(scale)
            local = smooth(np.minimum(err, .006)**2, 3, axis=0)**.5
            if step < 2:
                w = 1/np.maximum(1,err/np.maximum(scale,1e-8))
            else:
                w = 1/(1+(local/(2.6*sigma+1e-8))**4)
                w /= 1+(err/(3*sigma+1e-8))**2
                w = np.maximum(w, .0001)
        beta, err, lhs = fit(w)
        # Marginal precision for the two absorption coefficients.
        info = lhs[:,6:,6:] - lhs[:,6:,:6] @ np.linalg.solve(lhs[:,:6,:6],lhs[:,:6,6:])
        blue, red = beta[:,6:].T
        reliability = np.minimum(1, w.sum(axis=1)/15)
        def average(x):
            return smooth(x, 30)
        # Correct the slope for correlated errors in both regressors.
        cov = np.linalg.inv(info)*(.80*sigma)**2
        cross = blue*red - cov[:,0,1]
        power = blue**2 - cov[:,0,0]
        weight = reliability**2
        for _ in range(3):
            ratio = average(cross*weight)/np.maximum(average(power*weight),1e-12)
            ratio = np.clip(ratio,.4,1.55)
            weight = reliability**2/(1+((red-blue*ratio)/(2.3*sigma+1e-8))**2)
        direction = np.stack([np.ones(n),ratio],axis=1)
        a = (info @ direction[...,None])[...,0]
        precision = (a*direction).sum(axis=1)
        x = (a*beta[:,6:]).sum(axis=1)/precision

        # Recover phase through short tracking outages, then fit a moving
        # pulse template in phase coordinates instead of filtering in Hz.
        idx = np.arange(n)
        stable = precision > .18*np.median(precision)
        z = np.interp(idx,idx[stable],x[stable])
        z = np.clip(z,-3*np.std(z),3*np.std(z))
        freq, loc, spectrum = signal.stft(z,fs=30,window=('gaussian',25),
                                               nperseg=151,noverlap=143,nfft=512)
        freq_band = np.flatnonzero((freq>.65)&(freq<2.8))
        ridge = freq[freq_band[np.argmax(abs(spectrum[freq_band]),axis=0)]]
        base = np.cumsum(np.interp(idx,loc*30,ridge))*(2*np.pi/30)
        mix = smooth(z*np.exp(-1j*base),12)
        phase = base + np.unwrap(np.angle(mix))
        def regress(phase,width,order):
            m = phase[:,None]*np.arange(1,order+1)
            basis = np.column_stack((np.cos(m),np.sin(m)))
            wt = np.minimum(precision/np.median(precision),2)
            def blur(z):
                return smooth(z,width,axis=0)
            mat = blur(basis[:,:,None]*basis[:,None,:]*wt[:,None,None])
            vec = blur(basis*(x*wt)[:,None])
            coef = np.linalg.solve(mat+.0001*np.eye(2*order),vec[...,None])[...,0]
            return (basis*coef).sum(axis=1), np.arctan2(coef[:,order],coef[:,0])
        for width in (12,9):
            _, offset = regress(phase,width,3)
            phase -= np.unwrap(offset)
        result, _ = regress(phase,10,3)
        return np.stack((ratio*result, 2*result, result))
