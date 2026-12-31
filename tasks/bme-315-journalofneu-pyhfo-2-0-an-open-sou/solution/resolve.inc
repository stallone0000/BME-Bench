    def resolve(self, raw, band):
        # Estimate coherent interference from flanks across the contact string.
        t = np.arange(-256,256)
        flank = (abs(t)>99) & (abs(t)<235)
        grid = np.arange(22,80)
        background = np.fft.rfft(band*flank,512)[:,:,grid]
        line = grid[np.sum(abs(background)**2,axis=1).argmax(1)]
        harmonic = np.exp(2j*np.pi*line[:,None]*t/512)
        coeff = np.mean((band*harmonic[:,None,:])[:,:,flank],axis=2)
        clean = band - 1.15*(coeff[:,:,None].conj()*harmonic[:,None,:]).real
        analytic = signal.hilbert(clean,axis=-1)
        field = analytic[:,0]-.37*analytic[:,1]-.39*analytic[:,2]
        region = slice(156,357)
        y = field[:,region]
        # Windowed chirp search. Keep the most coherent seed, refine jointly.
        x = t[None,region]
        taper = np.exp(-.5*(x/31)**2)
        slopes = np.arange(-2,3)*.0017
        probe = taper*np.exp(-.5j*slopes[:,None]*x**2)
        spectra = np.fft.fft(y[:,None,:]*probe,512)[:,:,27:112]
        pick = abs(spectra).reshape(len(y),-1).argmax(1)
        k = slopes[pick//85,None]
        w = (27+pick[:,None]%85)*(2*np.pi/512)
        m = np.zeros_like(w)
        s = m+29
        # Variable projection of complex gain; normalized tangent coordinates
        # under the squared Gaussian weight have diagonal moment matrix.
        def total(a):
            return a.sum(1,keepdims=True)
        for _ in range(7):
            z = (x-m)/s
            g = np.exp(-.5*z*z)
            demod = y*np.exp(-1j*x*(w+.5*k*x))*g
            amp = total(demod)
            res = demod*amp.conj()/(abs(amp)**2+1)
            first = 2*total(z*res)
            second = 2*total((z*z-.5)*res)
            dk = np.clip(2*second.imag/s**2,-.0012,.0012)
            w = np.clip(w+np.clip(first.imag/s,-.045,.045)-dk*m,.32,1.43)
            k = np.clip(k+dk,-.005,.005)
            m = np.clip(m+s*np.clip(first.real,-.5,.5),-74,74)
            s = np.clip(s*np.exp(np.clip(second.real,-.27,.27)),16,45)
        # Regularize noisy duration estimates before reprojecting the field.
        fitted_width = s
        s = np.clip(.90*s + 2.6, 18.5, 41)
        z = (t-m)/s
        base = np.exp(-.5*z*z+1j*t*(w+.5*k*t))
        norm = total(abs(base)**2)
        a,b,c = (np.sum(analytic*base[:,None].conj(),axis=2)/norm).T
        # Remove leakage of spatially broad synchronous sources.
        gain = a-.29*(c-.03*a)-.24*(b+.32*a)
        packet = (gain[:,None]*base).real
        local = raw[:,0]-.32*raw[:,1]-.12*raw[:,2]-1.1*packet
        # Competing damped-resonance fits with free onset and decay.
        # Filter backwards after removing the estimated carrier phase.
        coherent = analytic[:,0,region]*np.exp(-1j*x*(w+.5*k*x))
        ringing = np.zeros_like(s)
        for decay in (17,30,49):
            alpha = np.exp(-1/decay)
            proj = signal.lfilter([np.sqrt(1-alpha**2)], [1,-alpha], coherent[:,::-1])[:,::-1]
            ringing = np.maximum(ringing,np.max(abs(proj)*(abs(x-m+17)<26),axis=1,keepdims=True))
        ratio = (ringing/(abs(a[:,None])*np.sqrt(norm)+1)).ravel()
        # Reject implausibly impulsive events even if the front end rings.
        impulsive = np.max(abs(np.diff(raw[:,0,region],axis=-1)),axis=1)
        # Whiten the low-frequency background before matching sharp transients.
        # Estimate noise scale from matched responses in both flanks.
        spike = np.zeros(len(y))
        for scale in (7,10,14):
            h = np.arange(-64,65)/scale
            filt = np.exp(-.5*h*h)-.46*np.exp(-.5*((h-2.1)/2.1)**2)
            filt -= filt.mean()
            white = filt - 42*np.gradient(np.gradient(filt))
            white /= np.dot(white,filt)
            curve = signal.fftconvolve(local,white[None,::-1],axes=1,mode='same')
            sig = np.median(abs(curve[:,flank]),axis=1)*1.4826
            score = np.max(abs(curve)*(abs(t-m)<29),axis=1)
            spike = np.maximum(spike,score/(.55*sig+3.9))
        return dict(contacts=(a,b,c),source=packet,center=m,width=s,fitted_width=fitted_width,
                    ratio=ratio,impulse=impulsive,spike=spike)
