from pathlib import Path
root=Path(__file__).resolve().parent
s=(root/'prelim.py').read_text()
s=s[:s.index('def unmix')]+'''def unmix(x):
    # Track both ocular and muscle leakage using local multivariate ridge
    # regression of the cortical mixtures on the measured artifact spectra.
    n = len(x)
    art = x[:,:,3:5]
    signal = x[:,:,:3]
    gram = art @ art.swapaxes(-1,-2)
    cross = signal @ art.swapaxes(-1,-2)
    windows = np.arange(16)
    kernel = np.exp(-.5*((windows[:,None]-windows)/1.65)**2)
    def smooth(x):
        return np.einsum('ij,njkl->nikl',kernel,x)
    reg = smooth(gram)+85*np.eye(2)
    slopes = smooth(cross) @ np.linalg.inv(reg)
    cleaned = signal - slopes @ art
    influence = np.trace(gram @ np.linalg.inv(reg),axis1=-2,axis2=-1)
    p = (cleaned.reshape(n,16,3,2,10)**2).sum(-1)
    p = p.transpose(0,1,3,2).reshape(n,16,6)
    p /= (1-influence[...,None]/20)
    return p, REF**2 * influence[...,None]*.06


def transient(obs,var):
    # Robust paired left, center, right log contrasts followed by a
    # three-window median to reject isolated physiological events.
    d = .5*(obs[:,:,:3]-obs[:,:,3:])
    tilt = np.median(d,axis=2)
    padded = np.pad(tilt,((0,0),(1,1)))
    smooth = np.median(np.stack([padded[:,i:i+11] for i in range(3)]),axis=0)
    est = (.4*tilt+.6*smooth).clip(-.27,.27)
    est *= np.clip(abs(est)/.095,0,1)
    return est[...,None]*np.repeat([1.,-1.],3), .0008


'''+s[s.index('def estimate'):]
(root.parent/'a-controls/strong_competent_baseline/estimator.py').write_text(s)
