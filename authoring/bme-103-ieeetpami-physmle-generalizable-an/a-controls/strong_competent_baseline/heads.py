    from scipy.interpolate import PchipInterpolator
    x = rgb[1]
    # Fractional peak timing with an adaptive refractory period.
    f,p = signal.welch(x,fs=fps,nperseg=270,nfft=1024)
    main = f[np.argmax(p*((f>.65)&(f<2.8)))]
    i = signal.find_peaks(x,prominence=.85*np.std(x),distance=max(9,.55*fps/main))[0]
    peaks = i+.5*(x[i-1]-x[i+1])/(x[i-1]-2*x[i]+x[i+1])
    phase = PchipInterpolator(peaks,np.arange(len(peaks)))
    hr = 10*(phase(centers+89.5)-phase(centers-90.5))
    rates, levels = [], []
    freq = np.arange(9,24.01,.05)
    grid = np.arange(len(x))/fps
    # Combine modulation of instantaneous rate and systolic height.
    modulation = np.array([phase(grid*fps,1)*1800, PchipInterpolator(peaks,x[i])(grid*fps)])
    for c in centers:
        clip = modulation[:,c-240:c+240]
        t = np.arange(clip.shape[1])/fps
        clip = clip-np.polyval(np.polyfit(t,clip.T,2)[:,0],t)[None,:]*np.array([[1],[0]])
        clip[1] -= np.polyval(np.polyfit(t,clip[1],2),t)
        power = abs(np.fft.rfft(clip*np.hanning(len(t)),n=36000,axis=1)[:,180:481])**2
        votes = power/(power.sum(axis=1,keepdims=True)+1e-18)
        rates.append(freq[(votes[0]+votes[1]).argmax()])
        r,_,b = rgb[:,c-60:c+60]
        levels.append(np.interp(r.std()/b.std(),anchors[::-1],[100,80]))
    return peaks,np.clip(hr,38,180),np.clip(rates,9,24),np.array(levels)
