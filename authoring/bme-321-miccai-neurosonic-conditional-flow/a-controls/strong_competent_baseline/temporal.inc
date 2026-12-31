    @staticmethod
    def align(p, w, d):
        import numpy as np
        h = p['h']
        n = len(d)
        a,b,c = np.maximum(d,0),1-abs(d),np.maximum(-d,0)

        def forward(x):
            y = np.array([np.convolve(u,v)[:n] for u,v in zip(x,h)])
            out = a*np.roll(y,1,1)+b*y+c*np.roll(y,-1,1)
            out[:,[0,-1]]=0.
            return out

        def adjoint(y):
            y = y.copy()
            y[:,[0,-1]]=0.
            r = np.roll(a*y,-1,1)+b*y+np.roll(c*y,1,1)
            return np.array([np.convolve(u[::-1],v)[:n][::-1] for u,v in zip(r,h)])

        x = np.zeros_like(w)
        y = x
        for it in range(55):
            lap = 2*y-np.roll(y,1,1)-np.roll(y,-1,1)
            grad = adjoint(forward(y)-w)+.016*(2*lap-np.roll(lap,1,1)-np.roll(lap,-1,1))+.006*y+.004
            prev,x = x,(y-.59*grad).clip(0,1.3)
            y = x+(x-prev)*(it/(it+3))
        # Empirical Bayes shrinkage towards the nearest calibrated vowel rays.
        vowels = p['vowels']
        rays = vowels/np.linalg.norm(vowels,axis=1,keepdims=True)
        coeff = rays @ x
        mse = np.maximum(0,(x*x).sum(0)-coeff**2)
        from scipy.special import softmax
        post = softmax(-mse/(.006+.005*coeff**2),axis=0)
        target = rays.T@(post*coeff)
        weight = .83*np.exp(-mse.min(0)/.035)
        out = x + weight*(target-x)
        return out.clip(0,1.3)
