
def reconstruct(self, merged):
    from scipy.signal import stft, istft, resample_poly
    fs = self.records[0]['fs']
    summary = merged.iloc[0,:12].to_numpy(float).reshape(3,4)
    quality = np.clip(2 / (np.linalg.norm(summary, axis=1)+1e-8), .55, 1)
    normals = np.stack([r['normal'] for r in self.records])
    weights = np.stack([r['weight'] for r in self.records])
    # Pool plane constraints then refine the subject line with a robust loss.
    def scatter(w):
        return normals.transpose(0,2,1) @ (normals*w[:,:,None])

    def pool(cov):
        power = cov.trace(axis1=1, axis2=2)
        return (cov*(quality/(power+6))[:, None, None]).sum(0)

    cov = scatter(weights)
    for _ in range(3):
        shared = pool(cov)
        axis = np.linalg.eigh(shared)[1][:, 0]
        err = normals @ axis
        cov = scatter(weights / (1 + (err/.085)**2))
    local = np.linalg.eigh(cov + 8*shared)[1][:, :, 0]
    v = np.stack([r['v'] for r in self.records])
    p = local[:,None,:] - (v * local[:,None,:]).sum(2,keepdims=True)*v
    length2 = (p*p).sum(2)
    x = np.stack([r['band'] for r in self.records])
    traces = (p*x).sum(2) / np.maximum(.27, length2)
    kw = dict(fs=50, nperseg=100, noverlap=95, nfft=200)
    f, _, spec = stft(traces, **kw)
    amp = abs(spec)
    region = (f >= 4.25) & (f <= 6.25)
    strength = np.mean(np.minimum(amp,.25)**1.65, axis=-1)
    votes = strength/(strength.max(axis=1,keepdims=True)+.001)
    base = f[np.argmax((votes.T @ quality)*region)]
    dist = (f-base)[None,:,None]
    prior = np.exp(-.5*(dist/.69)**2)
    peak = (amp*prior).max(axis=1,keepdims=True)
    floor = np.clip(2.4*np.median(amp[:,region], axis=(1,2),keepdims=True), .059, .092)
    gate = 1/(1+(floor/(peak+1e-8))**5)
    gate = gate/(1+(dist/1.08)**8)
    _, trace = istft(spec*gate, **kw)
    out = resample_poly(trace, fs//50, 1, axis=1)[:,:len(self.records[0]['signal'])]
    out = 1.045*out[:,:,None] * local[:,None,:]
    return out / np.maximum(1, np.linalg.norm(out, axis=-1, keepdims=True)/1.65)
