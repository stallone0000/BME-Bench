        import numpy as np
        from scipy.signal import fftconvolve, find_peaks
        h = kernel[0,0]
        projection = np.linalg.solve(np.cov(quiet),radar)
        score = fftconvolve(projection,h[:,::-1],mode='same',axes=1).sum(0)
        n = len(score)
        peaks = find_peaks(score,distance=.67*(n-230)/(count-1))[0]
        preferred = peaks[(peaks>70)&(peaks<n-75)]
        if len(preferred)>=count:
            peaks = preferred
        if len(peaks)<count:
            return np.linspace(125,n-125,count)
        return np.sort(peaks[np.argsort(score[peaks])[-count:]])
