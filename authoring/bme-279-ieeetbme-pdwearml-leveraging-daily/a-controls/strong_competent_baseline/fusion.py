
def reconstruct(self, merged):
    from scipy.signal import lfilter, resample_poly
    from scipy.ndimage import maximum_filter1d
    from utils_watch import ANALYSIS_RATE, _input_filter, smooth

    def _power(x):
        return (x.conj() * x).real

    def _ridge(signal, quality, center=None):
        """Score the frequency grid or follow a smooth per-record ridge."""
        n = len(signal)
        time = np.arange(n) / ANALYSIS_RATE
        freq = np.arange(3.8, 6.91, 0.1)
        oscillators = np.exp(2j * np.pi * time[:, None] * freq)
        projection = smooth((signal * quality)[:, None] * oscillators.conj(), 0.24)
        energy = _power(projection)
        if center is None:
            return freq, np.sum(np.minimum(energy, 0.45), axis=0)
    
        grid = np.arange(0, n, 5)
        emission = np.log1p(energy[grid] / 0.015)
        emission -= 0.075 * ((freq - center) / 0.62)**4
        delta = freq[:, None] - freq
        cost = 16 * delta**2
        score = emission[0]
        predecessors = np.empty(emission.shape, dtype=int)
        for i in range(1, len(grid)):
            move = score[:, None] - cost
            predecessors[i] = np.argmax(move, axis=0)
            score = emission[i] + np.max(move, axis=0)
        path = np.empty(len(grid), dtype=int)
        path[-1] = np.argmax(score)
        for i in range(len(grid)-1, 0, -1):
            path[i-1] = predecessors[i, path[i]]
        frequency = smooth(np.interp(np.arange(n), grid, freq[path]), 0.10)
        return np.exp(2j * np.pi / ANALYSIS_RATE * np.cumsum(frequency))
    
    
    # A loaded shear plane moves around the anatomical line at nearly
    # constant inclination. Find a common cone despite missing sectors.
    rms = merged.iloc[0,:12].to_numpy(float).reshape(3,4)
    trust = np.clip(3 / (np.linalg.norm(rms, axis=1)+1e-6), .5, 1)
    normals = np.concatenate([r['normal'] for r in self.records])
    weights = np.concatenate([t*r['confidence'] for t,r in zip(trust,self.records)])
    scatter = normals.T @ (weights[:,None]*normals)
    axis = np.linalg.eigh(scatter)[1][:,-1]
    for _ in range(5):
        dots = normals @ axis
        aligned = normals * np.sign(dots)[:,None]
        good = weights / (1+((abs(dots)-np.median(abs(dots)))/.09)**2)
        center = good @ aligned / (good.sum()+1e-8)
        delta = aligned - center
        axis = np.linalg.eigh(delta.T @ (good[:,None]*delta) - .003*scatter)[1][:,0]


    def prepare(r):
        # Track both loaded directions. Interpolate normal projectors across
        # fades, then use a distortionless beam in the remaining dimension.
        n, c = r['normal'], r['confidence']
        projector = n[:,:,None]*n[:,None,:]*c[:,None,None]
        kernel = smooth(projector, .10) + .24*smooth(projector, .55)
        normal = np.linalg.eigh(kernel)[1][:,:,2]
        dots = normal @ axis
        beam = normal * (dots/np.maximum(.38,dots**2))[:,None]
        residual = np.sum(r['fund']*beam,axis=1)
        return residual, r['reliability'] * (.5+.5*c)

    batches = [prepare(r) for r in self.records]
    spectra = [_ridge(*batch) for batch in batches]
    grid = spectra[0][0]
    power = np.sum([t*s/max(s.max(),.1) for t,(_,s) in zip(trust,spectra)], axis=0)
    center = grid[np.argmax(power*((grid>=4.4)&(grid<=6.25)))]

    def recover(residual, w):
        carrier = _ridge(residual,w,center)
        envelope = smooth(residual*w*carrier.conj(),.115)/np.maximum(.15,smooth(w,.115))
        level = smooth(abs(envelope),.22)
        peak = maximum_filter1d(level,51)
        background = np.clip(np.quantile(level,.22),.045,.15)
        gate = np.clip((peak-.14-.8*background)/.11,0,1)
        gate *= 1/(1+((.045+1.2*background)/(level+1e-7))**6)
        return (1.04*(carrier*envelope).real*gate)[:,None]*axis

    fs = self.records[0]['fs']
    out = np.stack([recover(*batch) for batch in batches])
    raw = resample_poly(out, fs//ANALYSIS_RATE, 1, axis=1, padtype="line")
    y = lfilter(*_input_filter(fs), raw-raw.mean(axis=1,keepdims=True),axis=1)
    return y / np.maximum(1,np.linalg.norm(y,axis=2,keepdims=True)/1.99)
