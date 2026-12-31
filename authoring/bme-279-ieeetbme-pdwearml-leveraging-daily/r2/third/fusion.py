
def reconstruct(self, merged):
    from scipy.signal import lfilter, resample_poly
    from scipy.linalg import solveh_banded
    from scipy.ndimage import maximum_filter1d
    from utils_watch import ANALYSIS_RATE, _input_filter, smooth

    def _power(x):
        return (x.conj() * x).real

    def _fit(gram, target, curvature, ridge, step=4):
        """Regularized least squares on a piecewise linear time grid."""
        n, rank = target.shape
        cell, remainder = np.divmod(np.arange(n), step)
        right = remainder / step
        left = 1 - right
        nodes = cell[-1] + 2
        rhs = np.empty((nodes, rank))
        # Store the lower band of the normal equations. Each observation
        # touches two adjacent knots and each curvature term touches three.
        system = np.zeros((2 * rank + 1, nodes * rank))
        for i in range(rank):
            rhs[:, i] = (np.bincount(cell, left * target[:, i], minlength=nodes)
                         + np.bincount(cell + 1, right * target[:, i], minlength=nodes))
            for j in range(rank):
                element = gram[:, i, j]
                if i >= j:
                    system[i-j, j::rank] = (
                        np.bincount(cell, left**2 * element, minlength=nodes)
                        + np.bincount(cell + 1, right**2 * element, minlength=nodes))
                system[rank+i-j, j:-rank:rank] = np.bincount(
                    cell, left * right * element, minlength=nodes-1)

            diagonal = system[0, i::rank]
            diagonal += ridge[i]
            diagonal[:-2] += curvature[i]
            diagonal[1:-1] += 4 * curvature[i]
            diagonal[2:] += curvature[i]
            system[rank, i:-2*rank:rank] -= 2 * curvature[i]
            system[rank, i+rank:-rank:rank] -= 2 * curvature[i]
            system[2*rank, i:-2*rank:rank] += curvature[i]

        coeff = solveh_banded(system, rhs.ravel(), lower=True,
                              check_finite=False).reshape(nodes, rank)
        return left[:, None] * coeff[cell] + right[:, None] * coeff[cell + 1]


    def evidence(batch):
        # Complex baseband on a sparse clock preserves the phase of the
        # oversampled carrier while reducing the cost of the frequency bank.
        _, _, quality, _, _, residual = batch
        n = len(residual)
        t = np.arange(0,n,3)
        bank = np.exp(-2j*np.pi/ANALYSIS_RATE*t[:,None]*grid)
        amplitudes = smooth(((residual*quality)[::3])[:,None]*bank,.24/3)
        return _power(amplitudes)

    def _ridge(energy, center, n):
        freq = grid
        clock = np.arange(0,n,6)
        emission = np.log1p(energy[::2] / 0.015)
        emission -= 0.075 * ((freq - center) / 0.62)**4
        delta = freq[:, None] - freq
        cost = 16 * delta**2
        score = emission[0]
        predecessors = np.empty(emission.shape, dtype=int)
        for i in range(1, len(clock)):
            move = score[:, None] - cost
            predecessors[i] = np.argmax(move, axis=0)
            score = emission[i] + np.max(move, axis=0)
        path = np.empty(len(clock), dtype=int)
        path[-1] = np.argmax(score)
        for i in range(len(clock)-1, 0, -1):
            path[i-1] = predecessors[i, path[i]]
        frequency = smooth(np.interp(np.arange(n), clock, freq[path]), 0.10)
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
    side = np.linalg.svd(axis[None,:])[2][1:].T

    def prepare(r):
        x, h = r['fund'], r['high']
        z, v = x @ axis, x @ side
        a, b = h @ axis, h @ side
        w = r['reliability']
        gram = (b.conj()[:,:,None]*b[:,None,:]).real * w[:,None,None]
        rhs = (b.conj()*a[:,None]).real * w[:,None]
        beta = _fit(gram, rhs, [1.4]*2, [.005]*2)
        return z, v, w, gram, rhs, z - np.sum(v*beta, axis=1)

    batches = [prepare(r) for r in self.records]
    grid = np.arange(3.8, 6.91, .1)
    maps = [evidence(b) for b in batches]
    spectra = [np.minimum(m,.45).sum(0) for m in maps]
    power = np.sum([t*s/max(s.max(),.1) for t,s in zip(trust,spectra)],axis=0)
    center = grid[np.argmax(power*((grid>=4.4)&(grid<=6.25)))]

    def recover(energy, z, v, w, gram, rhs, residual):
        # Two real, time-varying transfer coefficients and the two signed
        # components of the envelope compete for the same three channels.
        carrier = _ridge(energy,center,len(z))
        design = np.column_stack((v, carrier, 1j*carrier))
        G = (design.conj()[:,:,None]*design[:,None,:]).real * w[:,None,None]
        R = (design.conj()*z[:,None]).real * w[:,None]
        G[:,:2,:2] += 3*gram
        R[:,:2] += 3*rhs
        for it in range(4):
            reg = G.copy()
            if it:
                strength = smooth(abs(signal),.18)
                shrink = .32/(1+(strength/.138)**6)
                reg[:,2,2] += shrink
                reg[:,3,3] += shrink
            coeff = _fit(reg,R,[7,7,30,30],[.009,.009,.024,.024])
            signal = carrier*(coeff[:,2]+1j*coeff[:,3])
        level = smooth(abs(signal), .20)
        # A single impact can yield a very high peak. Require coherent
        # oscillation over several cycles, allowing for the ramp on one side.
        baseband = signal*carrier.conj()
        robust = baseband/np.maximum(1,abs(baseband)/.32)
        sustained = abs(smooth(robust,.38))
        peak = maximum_filter1d(sustained, 53)
        gate = np.clip((peak-.112)/.078,0,1)*np.clip((level-.052)/.078,0,1)
        return (1.061*signal.real*gate)[:,None]*axis

    fs = self.records[0]['fs']
    out = np.stack([recover(m,*b) for m,b in zip(maps,batches)])
    raw = resample_poly(out, fs//ANALYSIS_RATE, 1, axis=1, padtype="line")
    y = lfilter(*_input_filter(fs), raw-raw.mean(axis=1,keepdims=True),axis=1)
    return y / np.maximum(1,np.linalg.norm(y,axis=2,keepdims=True)/1.99)
