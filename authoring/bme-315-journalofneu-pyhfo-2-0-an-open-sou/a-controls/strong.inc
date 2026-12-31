    def resolve(self, raw, band):
        # Differential montage. Multi-window coherent chirp bank with
        # sub-bin ridge interpolation and temporal moment refinement.
        a = signal.hilbert(band,axis=-1)
        x = a[:,0]-.35*a[:,1]-.57*a[:,2]
        t = np.arange(512)-256
        slopes = np.arange(-3,4)*.0012
        best = np.zeros(len(x))
        w = np.zeros_like(best)
        rate = np.zeros_like(best)
        for width in (20,35):
            bank = np.exp(-.5*(1/width**2+1j*slopes[:,None])*t*t)
            mag = abs(np.fft.fft(x[:,None]*bank,axis=-1))
            idx = mag[:,:,28:111].reshape(len(x),-1).argmax(1)
            row = (np.arange(len(x)),idx//83)
            binid = idx%83+28
            l,c,r = [mag[row+(binid+d,)] for d in [-1,0,1]]
            score = c/np.sqrt(width)
            take = score>best
            best[take]=score[take]
            w[take]=(binid+.5*(r-l)/np.maximum(2*c-r-l,1))[take]*(2*np.pi/512)
            rate[take]=slopes[idx//83][take]
        osc = np.exp(1j*(w[:,None]+.5*rate[:,None]*t)*t)
        # Coherent envelope and flank noise compensation
        h = np.exp(-.5*(np.arange(-36,37)/10)**2)
        env = abs(signal.fftconvolve(x*osc.conj(),h[None]/h.sum(),axes=1,mode='same'))
        floor = np.median(env[:,abs(t)>110],axis=1,keepdims=True)
        wt = np.maximum(env**2-1.8*floor**2,0)*(abs(t)<=80)
        wt /= np.maximum(wt.sum(1,keepdims=True),1e-8)
        center = (wt*t).sum(1,keepdims=True)
        width = np.sqrt(np.clip(2*(wt*(t-center)**2).sum(1,keepdims=True)-100,17**2,43**2))
        base = osc*np.exp(-.5*((t-center)/width)**2)
        contacts = (a*base[:,None].conj()).sum(2)/(abs(base)**2).sum(1,keepdims=True)
        src = (base*(contacts[:,0]-.28*contacts[:,2])[:,None]).real
        # Multi-scale sharp deflections in the residual
        from scipy.ndimage import gaussian_filter1d
        res = raw[:,0]-.3*raw[:,1]-src
        score = np.zeros(len(x))
        broad = gaussian_filter1d(res,20)
        for size in (3,7):
            peak = abs(gaussian_filter1d(res,size)-broad)
            strength = np.max(peak*(abs(t-center)<32),axis=1)
            noise = np.median(peak[:,abs(t)>100],axis=1)
            score = np.maximum(score,strength/(3+noise))
        edges = np.rint(256+center+width*np.array([-2,2]))
        return dict(contacts=contacts,score=score,edges=edges,src=src,env=env,center=center,width=width)
