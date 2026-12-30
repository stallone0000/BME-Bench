    peaks = signal.find_peaks(rgb[1],distance=10,prominence=.75*rgb[1].std())[0]
    hr = [hr_fft(rgb[1,c-120:c+120],fs=fps)[0] for c in centers]
    rr = rr_cal(rgb[1])
    sat = np.interp(rgb[0].std()/rgb[2].std(),anchors[::-1],[100,80])
    return (peaks.astype(float),np.clip(hr,38,180),np.full(len(hr),np.clip(rr,9,24),float),
            np.full(len(hr),sat))
