    @staticmethod
    def recover(regions,context):
        from scipy.signal import butter, sosfiltfilt
        from scipy.ndimage import gaussian_filter1d as smooth
        n = regions.shape[1]
        def hp(x):
            return sosfiltfilt(butter(3,.56,fs=30,btype='highpass',output='sos'),x)
        x = hp(regions)
        r = hp(context)
        design = np.vstack([r, np.diff(r,prepend=r[:,:1],axis=1)]).T
        clean = np.zeros_like(x)
        norm = np.zeros(n)
        for c in range(0,n+1,60):
            s = slice(max(0,c-180),min(c+180,n))
            win = .5+.5*np.cos((np.arange(n)[s]-c)*np.pi/180)
            a, b = design[s], x[:,s].T
            w = win[None,:]
            for _ in range(4):
                atw = a.T[None,:,:]*w[:,None,:]
                coeff = np.linalg.solve(atw@a+np.eye(6)*3,(atw@b.T[:,:,None]))
                resid = b.T-(a@coeff)[:,:,0]
                w = win*np.minimum(1,1.7/(abs(resid)+1e-8))
            clean[:,s] += win*resid
            norm[s] += win
        clean /= norm
        clean /= np.maximum(.25,np.median(abs(clean),axis=1,keepdims=True))
        med = np.median(clean,axis=0)
        for _ in range(3):
            err = clean-med
            var = .18+smooth(np.minimum(err**2,16),10,axis=1)
            weight = np.minimum(1,1.3/(abs(err)+1e-6))/var
            med = (weight*clean).sum(0)/weight.sum(0)
        y = sosfiltfilt(butter(4,[.65,6],fs=30,btype='bandpass',output='sos'),med)
        y /= y.std()
        centers = np.arange(0,n,10)
        bpms = np.arange(42,168,2)
        win = np.hanning(121)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(y,60,mode='reflect'),121)[centers]
        fft = np.fft.rfft(frames*win,1800)
        power = abs(fft)**2
        score = power[:,bpms]+.52*power[:,2*bpms]+.20*power[:,3*bpms]
        score /= score.max(1,keepdims=True)+1e-9
        penalty = ((bpms[:,None]-bpms)/10.)**2
        path = []
        value = score[0]
        for row in score[1:]:
            v = value[:,None]-penalty
            path.append(v.argmax(0))
            value = row+v.max(0)
        idx = [value.argmax()]
        for p in path[::-1]:
            idx.append(p[idx[-1]])
        rate = bpms[idx[::-1],None]
        freq = np.arange(901)
        mask = sum(amp*np.exp(-.5*((freq-j*rate)/width)**4)
                   for j,amp,width in [(1,1,27),(2,.93,32),(3,.64,38)])
        rec = np.fft.irfft(fft*np.minimum(1,mask))[:,:121]
        out = np.zeros(n+120)
        for i,row in zip(centers,rec):
            out[i:i+121] += row*win
        y = out[60:-60]
        y = np.clip((y-y.mean())/y.std(),-3.8,3.8)
        return (y-y.mean())/y.std()
