    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d as smooth
    y = rgb[1]
    i = signal.find_peaks(y,distance=9,prominence=.5*np.std(y))[0]
    peaks = i + .5*(y[i-1]-y[i+1])/(y[i-1]-2*y[i]+y[i+1])
    if len(peaks)<4:
        raise ValueError("no usable cycles")
    t = np.arange(len(y))
    clock = PchipInterpolator(peaks, np.arange(len(peaks)))
    phase = clock(t)
    hr = 10*(clock(centers+89.5)-clock(centers-90.5))
    volume = PchipInterpolator(peaks, y[i])(t)
    # Derive respiration from two independently modulated observables.
    # Reject slow changes in the heart clock before estimating local phase.
    rates = []
    for series in (np.gradient(phase)*1800, volume):
        band = signal.butter(4,[.135,.435],btype='bandpass',fs=fps,output='sos')
        s = signal.sosfiltfilt(band, series)
        analytic = signal.hilbert(s)
        ang = np.unwrap(np.angle(analytic))
        rates.append(ang)
    rr = []
    for c in centers:
        window = slice(c-210,c+211)
        grid = np.arange(-210,211)
        estimates = []
        for angle in rates:
            local = angle[window]
            slope = np.polyfit(grid,local,3)
            estimates.append((slope[2]+210**2*slope[0])*1800/(2*np.pi))
        rr.append(np.mean(estimates))
    ratio = smooth(rgb[0]*rgb[2],14)/np.maximum(smooth(rgb[2]**2,14),1e-14)
    sat = np.interp(ratio,anchors[::-1],[100,80])
    sat = np.array([sat[c-60:c+60].mean() for c in centers])
    return peaks, np.clip(hr,38,180), np.clip(rr,9,24), sat
