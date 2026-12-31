#!/bin/bash
set -eu
cd /workspace
sed -i 's/^def featureExtract(/def _frame_stats(/' utils_watch.py
cat >> utils_watch.py <<'PY'


def featureExtract(x, y, z, ACCW2, windowsize, overlapping, frequency):
    from scipy.signal import butter, sosfiltfilt
    fs = frequency
    r = _frame_stats(x, y, z, ACCW2, windowsize, overlapping, frequency)
    raw = r['signal'][:, :3]

    def select(low, high):
        sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
        return sosfiltfilt(sos, raw, axis=0)

    # Robust covariance against the movement and harmonics.
    slow = select(7.5, 14.5)
    band = select(3.3, 7.1)

    # Track the harmonic axis with overlapping half-second covariances.
    from scipy.ndimage import uniform_filter1d
    slow /= np.maximum(1,np.linalg.norm(slow,axis=1,keepdims=True)/.32)
    cov = uniform_filter1d(slow[:,:,None]*slow[:,None,:],fs//2,axis=0)
    values, vectors = np.linalg.eigh(cov[::fs//20])
    lines = vectors[:,:,-1].copy()
    for i in range(1,len(lines)):
        if lines[i] @ lines[i-1] < 0:
            lines[i] *= -1
    v = np.column_stack([np.interp(np.arange(len(band)),np.arange(len(lines))*(fs//20),x)
                         for x in lines.T])
    v /= np.maximum(1e-8,np.linalg.norm(v,axis=1,keepdims=True))
    # Subject line must lie in the local planes spanned by movement and tremor.
    n = np.cross(band,v)
    n /= np.maximum(1,np.linalg.norm(n,axis=1,keepdims=True)/.4)
    r.update(v=v, normal=n, band=band)
    return r
PY
sed -i '/^    def reconstruct/,$d' activity_combination_loader.py
cat >> activity_combination_loader.py <<'PY'
    def reconstruct(self, merged):
        from scipy.signal import stft, istft
        fs = self.records[0]['fs']
        d = np.linalg.eigh(sum(r['normal'].T@r['normal'] for r in self.records))[1][:,0]
        traces = []
        for r in self.records:
            v = r['v']
            q = d - v*(v@d)[:,None]
            traces.append((r['band']*q).sum(1) / np.maximum((q*q).sum(1), .26))

        kw = dict(fs=fs, nperseg=2*fs, noverlap=2*fs-fs//5, nfft=4*fs)
        f, _, S = stft(np.array(traces), **kw)
        keep = (f >= 3.5) & (f <= 6.75)
        freq = f[keep]
        A = np.abs(S[:, keep])
        # Capped subject consensus, with less confidence in high motion.
        weight = np.clip(1.4 / np.linalg.norm(merged.iloc[0,:12].to_numpy(float).reshape(3,4), axis=1), .65, 1)
        energy = np.minimum(A, .25).mean(axis=2)
        prior = weight @ (energy / (energy.max(axis=1, keepdims=True)+.001))
        centre = freq[prior.argmax()]
        penalty = ((freq[:,None]-freq)/.24)**2
        result = []
        for spectrum, amp in zip(S, A):
            # MAP ridge, shared centre and smooth transitions.
            benefit = np.log1p((amp/.032)**2) - .5*((freq[:,None]-centre)/.64)**2
            score = benefit[:, 0]
            parents = []
            for obs in benefit.T[1:]:
                options = score[:,None]-penalty
                parents.append(options.argmax(axis=0))
                score = options.max(axis=0)+obs
            path = [score.argmax()]
            for parent in reversed(parents):
                path.append(parent[path[-1]])
            path = path[::-1]
            peak = amp[path, np.arange(len(path))]
            floor = np.clip(2.4*np.median(amp), .055, .095)
            gate = 1/(1+(floor/(peak+1e-8))**4)
            mask = gate/(1+((f[:,None]-freq[path])/.85)**8)
            y = istft(spectrum*mask, **kw)[1][:len(traces[0])]
            result.append(np.clip(y, -1.4, 1.4)[:,None]*d)
        return np.array(result)
PY
